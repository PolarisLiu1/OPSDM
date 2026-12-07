"""Batch sampler mixing 2–4 contexts per training batch.

Each batch draws chunks from several episodes (round-robin fill) so:
  - Training sees multiple contexts per step (diversity).
  - No tail chunks are dropped when ``drop_last=false``.
  - Within an episode, chunk positions are randomly permuted each epoch (not
    consecutive ``chunk_idx``), while online replay still processes chunks in
    temporal order via ``chunk_idx`` sorting in the trainer.

Batches are shuffled each epoch; chunk order inside a batch follows the
per-episode shuffled queues via round-robin interleaving.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Iterator, Sized

import torch
from omegaconf import DictConfig

from verl.experimental.dataset.sampler import AbstractSampler

logger = logging.getLogger(__name__)


def _parse_extra_info(raw) -> dict:
    if raw is None:
        return {}
    if hasattr(raw, "item"):
        try:
            raw = raw.item()
        except Exception:
            pass
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return raw if isinstance(raw, dict) else {}


def _episode_key(extra: dict, row_idx: int) -> str:
    return str(
        extra.get("shared_context_id")
        or extra.get("episode_id")
        or row_idx,
    )


def _shuffle_episode_queues(
    episode_queues: dict[str, list[int]],
    *,
    seed: int,
    epoch: int,
) -> None:
    """Randomly permute chunk row indices within each context (in-place)."""
    gen = torch.Generator()
    gen.manual_seed(seed + epoch + 31)
    for ep, queue in episode_queues.items():
        if len(queue) <= 1:
            continue
        perm = torch.randperm(len(queue), generator=gen).tolist()
        episode_queues[ep] = [queue[i] for i in perm]


def _resolve_contexts_per_batch(sampler_cfg) -> tuple[int, int, int]:
    """Return (min_contexts, max_contexts, target_contexts)."""
    if sampler_cfg.get("contexts_per_batch") is not None:
        target = max(1, int(sampler_cfg.get("contexts_per_batch")))
        return target, target, target
    lo = max(1, int(sampler_cfg.get("contexts_per_batch_min", 2)))
    hi = max(lo, int(sampler_cfg.get("contexts_per_batch_max", 4)))
    target = max(lo, min(hi, int(sampler_cfg.get("contexts_per_batch_target", 3))))
    return lo, hi, target


def build_multi_context_batches(
    episode_queues: dict[str, list[int]],
    *,
    batch_size: int,
    contexts_min: int,
    contexts_max: int,
    contexts_target: int,
    drop_last: bool,
    episode_order: list[str],
    order_ptr: int = 0,
) -> tuple[list[list[int]], int, int]:
    """Pack batches by round-robin across 2–4 episodes until queues are empty."""
    batches: list[list[int]] = []
    dropped = 0
    ptr = order_ptr

    while True:
        active = [ep for ep in episode_order if episode_queues.get(ep)]
        if not active:
            break

        if len(active) == 1:
            n_ctx = 1
        elif len(active) < contexts_min:
            n_ctx = len(active)
        else:
            n_ctx = min(len(active), contexts_max, contexts_target)
            n_ctx = max(contexts_min, n_ctx)

        selected: list[str] = []
        scanned = 0
        idx = ptr % len(episode_order) if episode_order else 0
        while len(selected) < n_ctx and scanned < len(episode_order):
            ep = episode_order[idx]
            if episode_queues.get(ep) and ep not in selected:
                selected.append(ep)
            idx = (idx + 1) % len(episode_order)
            scanned += 1

        if not selected:
            break

        batch: list[int] = []
        while len(batch) < batch_size and any(episode_queues.get(ep) for ep in selected):
            progressed = False
            for ep in selected:
                if len(batch) >= batch_size:
                    break
                queue = episode_queues.get(ep) or []
                if not queue:
                    continue
                batch.append(queue.pop(0))
                progressed = True
            if not progressed:
                break

        if len(batch) == batch_size:
            batches.append(batch)
        elif batch and not drop_last:
            batches.append(batch)
        elif batch:
            dropped += len(batch)

        ptr = idx

    return batches, dropped, ptr


class EpisodeContextBatchSampler(AbstractSampler):
    """Yield dataset indices in multi-context batches with random chunk positions."""

    def __init__(self, data_source: Sized, data_config: DictConfig):
        self._data_source = data_source
        self._data_config = data_config
        sampler_cfg = data_config.get("episode_batch_sampler", {})
        self._batch_size = int(
            data_config.get("gen_batch_size", data_config.get("train_batch_size", 1)),
        )
        self._drop_last = bool(sampler_cfg.get("drop_last", False))
        self._shuffle_batches = bool(sampler_cfg.get("shuffle_batches", True))
        self._shuffle_chunks_within_context = bool(
            sampler_cfg.get("shuffle_chunks_within_context", True),
        )
        self._contexts_min, self._contexts_max, self._contexts_target = (
            _resolve_contexts_per_batch(sampler_cfg)
        )
        seed = data_config.get("seed")
        if seed is None:
            seed = data_config.get("data_loader_seed", 42)
        self._seed = int(seed)
        self._epoch = 0

        self._batches, self._dropped = self._build_batches()
        logger.info(
            "EpisodeContextBatchSampler: %d batches (size=%d), %d indices, "
            "%d indices dropped, contexts=%d-%d (target=%d), shuffle_batches=%s, "
            "shuffle_chunks_within_context=%s",
            len(self._batches),
            self._batch_size,
            len(self),
            self._dropped,
            self._contexts_min,
            self._contexts_max,
            self._contexts_target,
            self._shuffle_batches,
            self._shuffle_chunks_within_context,
        )

    def _dataframe(self):
        df = getattr(self._data_source, "dataframe", None)
        if df is None:
            raise AttributeError(
                "EpisodeContextBatchSampler requires RLHFDataset with .dataframe",
            )
        return df

    def _build_batches(self) -> tuple[list[list[int]], int]:
        df = self._dataframe()
        n = len(df)
        by_episode: dict[str, list[tuple[int, int]]] = defaultdict(list)

        for row_idx in range(n):
            extra = _parse_extra_info(df[row_idx].get("extra_info"))
            chunk_idx = int(extra.get("chunk_idx", 0) or 0)
            by_episode[_episode_key(extra, row_idx)].append((row_idx, chunk_idx))

        episode_queues: dict[str, list[int]] = {}
        for ep, items in by_episode.items():
            items.sort(key=lambda x: x[1])
            episode_queues[ep] = [row_idx for row_idx, _ in items]

        if self._shuffle_chunks_within_context:
            _shuffle_episode_queues(
                episode_queues,
                seed=self._seed,
                epoch=self._epoch,
            )

        episode_order = list(episode_queues.keys())
        if self._shuffle_batches and episode_order:
            gen = torch.Generator()
            gen.manual_seed(self._seed + self._epoch)
            perm = torch.randperm(len(episode_order), generator=gen).tolist()
            episode_order = [episode_order[i] for i in perm]

        batches, dropped, _ptr = build_multi_context_batches(
            episode_queues,
            batch_size=self._batch_size,
            contexts_min=self._contexts_min,
            contexts_max=self._contexts_max,
            contexts_target=self._contexts_target,
            drop_last=self._drop_last,
            episode_order=episode_order,
        )

        if self._shuffle_batches and batches:
            gen = torch.Generator()
            gen.manual_seed(self._seed + self._epoch + 17)
            perm = torch.randperm(len(batches), generator=gen).tolist()
            batches = [batches[i] for i in perm]

        return batches, dropped

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)
        self._batches, self._dropped = self._build_batches()

    def __iter__(self) -> Iterator[int]:
        for batch in self._batches:
            yield from batch

    def __len__(self) -> int:
        return sum(len(batch) for batch in self._batches)
