"""Load and split PersonaMem / PrefEval / Perma episodes for OPSDM parquet prep."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Iterable

from data_prep.opsdm_context import (
    messages_to_user_assistant_turns,
    split_context_to_turns,
)


def _split_mcq_prompt(content: str) -> tuple[str, str]:
    marker = "\n\nOptions:\n"
    if marker in content:
        question, options = content.split(marker, 1)
        return question.strip(), options.strip()
    return content.strip(), ""


def _turns_from_legacy_row(row: dict) -> list[str]:
    context = (row.get("context") or "").strip()
    if context:
        return split_context_to_turns(context)
    messages = row.get("messages")
    if isinstance(messages, list):
        return messages_to_user_assistant_turns(messages)
    return []

logger = logging.getLogger(__name__)

EpisodeWithMeta = tuple[int, str, list[str], str, dict]

AVAILABLE_DATASETS = (
    "personamem",
    "prefeval_explicit",
    "prefeval_implicit",
    "perma",
)

DEFAULT_PERMA_TRAIN_USERS = ("user354", "user334")

PERMA_JSONL_FILES = (
    "perma_user6_4_train.jsonl",
    "perma_user6_4_test_n.jsonl",
    "perma_user6_4_test_multi_n.jsonl",
    "perma_user6_4_test_c.jsonl",
    "perma_user6_4_test_multi_c.jsonl",
)


def parse_datasets_list(raw: str) -> list[str]:
    """Parse comma-separated dataset names (e.g. ``personamem,prefeval_explicit``)."""
    if not raw or not raw.strip():
        return ["personamem"]
    names = [p.strip().lower() for p in raw.split(",") if p.strip()]
    unknown = [n for n in names if n not in AVAILABLE_DATASETS]
    if unknown:
        raise ValueError(
            f"Unknown dataset(s): {unknown}. Choose from {list(AVAILABLE_DATASETS)}",
        )
    return names


def _ground_truth_from_row(row: dict) -> str:
    rm = row.get("reward_model") or {}
    if not isinstance(rm, dict):
        return ""
    gt = rm.get("ground_truth") or []
    if isinstance(gt, list) and gt:
        return str(gt[0])
    return str(gt) if gt else ""


def _extra_from_mcq_jsonl_row(
    row: dict,
    *,
    dataset: str,
    split: str,
    line_idx: int,
    first_chunk_only: bool = False,
) -> dict:
    """Build ``extra`` for legacy question-split JSONL (PrefEval / Perma)."""
    extra = dict(row.get("extra_info") or {})
    prompt_msgs = row.get("prompt") or []
    prompt_content = ""
    if isinstance(prompt_msgs, list) and prompt_msgs:
        prompt_content = str(prompt_msgs[0].get("content") or "")
    mcq_question, mcq_options = _split_mcq_prompt(prompt_content)
    ground_truth = _ground_truth_from_row(row)

    qid = str(
        extra.get("question_id")
        or extra.get("task_id")
        or f"{dataset}_{split}_{line_idx}",
    )
    question = {
        "question_id": qid,
        "question_type": str(extra.get("question_type") or extra.get("task_type") or ""),
        "topic": str(extra.get("topic") or "") if extra.get("topic") is not None else "",
        "end_index": int(extra.get("end_index") or 0),
        "mcq_question": mcq_question,
        "mcq_options": mcq_options,
        "mcq_ground_truth": ground_truth,
    }

    episode_id = qid
    if dataset == "perma":
        user_id = str(extra.get("user_id") or "")
        task_id = str(extra.get("task_id") or "")
        if user_id and task_id:
            episode_id = f"{user_id}_{task_id}"

    extra.update({
        "dataset": dataset,
        "data_source": f"opsdm_{dataset}",
        "split": split,
        "first_chunk_only": first_chunk_only,
        "episode_id": episode_id,
        "question_id": qid,
        "mcq_question": mcq_question,
        "mcq_options": mcq_options,
        "mcq_ground_truth": ground_truth,
        "curriculum_questions": [question],
        "curriculum_question_ids": [qid],
        "curriculum_n_questions": 1,
        "primary_question_id": qid,
        "primary_end_index": question["end_index"],
        "jsonl_line_idx": line_idx,
    })
    return extra


def _iter_jsonl_rows(path: str) -> Iterable[tuple[int, dict]]:
    with open(path, encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            yield line_idx, json.loads(line)


def _row_to_episode(
    line_idx: int,
    row: dict,
    *,
    dataset: str,
    split: str,
    first_chunk_only: bool,
) -> EpisodeWithMeta:
    turns = _turns_from_legacy_row(row)
    extra = _extra_from_mcq_jsonl_row(
        row,
        dataset=dataset,
        split=split,
        line_idx=line_idx,
        first_chunk_only=first_chunk_only,
    )
    episode_id = str(extra.get("episode_id") or f"{dataset}_{line_idx}")
    tier = str(extra.get("context_tier") or dataset)
    return line_idx, episode_id, turns, tier, extra


def load_prefeval_split(
    jsonl_path: str,
    *,
    dataset: str,
    train_size: int = 200,
    test_size: int = 800,
) -> tuple[list[EpisodeWithMeta], list[dict]]:
    """First ``train_size`` rows → train (first chunk only); next ``test_size`` → test JSONL."""
    rows = list(_iter_jsonl_rows(jsonl_path))
    n = len(rows)
    need = train_size + test_size
    if n < need:
        logger.warning(
            "%s has %d rows (< %d); using all %d for train, remainder for test",
            os.path.basename(jsonl_path), n, need, min(train_size, n),
        )

    train_rows = rows[:train_size]
    test_rows = rows[train_size:train_size + test_size]

    train_eps = [
        _row_to_episode(
            line_idx, row,
            dataset=dataset, split="train", first_chunk_only=True,
        )
        for line_idx, row in train_rows
    ]
    test_records = []
    for line_idx, row in test_rows:
        extra = _extra_from_mcq_jsonl_row(
            row, dataset=dataset, split="test", line_idx=line_idx, first_chunk_only=False,
        )
        test_records.append({
            "prompt": row.get("prompt"),
            "context": row.get("context"),
            "reward_model": row.get("reward_model"),
            "data_source": row.get("data_source") or "prefeval",
            "extra_info": {**dict(row.get("extra_info") or {}), **extra},
        })

    logger.info(
        "PrefEval %s: %d train (first chunk only) + %d test from %s",
        dataset, len(train_eps), len(test_records), os.path.basename(jsonl_path),
    )
    return train_eps, test_records


def _load_all_perma_rows(processed_dir: str) -> list[tuple[int, str, dict]]:
    """Load all Perma JSONL rows as ``(line_idx, source_file, row)``."""
    out: list[tuple[int, str, dict]] = []
    for fname in PERMA_JSONL_FILES:
        path = os.path.join(processed_dir, fname)
        if not os.path.isfile(path):
            logger.warning("Perma file missing: %s", path)
            continue
        for line_idx, row in _iter_jsonl_rows(path):
            out.append((line_idx, fname, row))
    return out


def load_perma_split(
    processed_dir: str,
    *,
    train_users: tuple[str, ...] | list[str],
) -> tuple[list[EpisodeWithMeta], list[dict]]:
    """Train personas → full chunks; all other personas → test JSONL."""
    train_set = {u.strip() for u in train_users if u.strip()}
    if not train_set:
        raise ValueError("perma train_users must be non-empty")

    all_rows = _load_all_perma_rows(processed_dir)
    seen_users = sorted({
        str((r.get("extra_info") or {}).get("user_id") or "")
        for _, _, r in all_rows
        if (r.get("extra_info") or {}).get("user_id")
    })
    test_users = sorted(u for u in seen_users if u not in train_set)

    train_eps: list[EpisodeWithMeta] = []
    test_records: list[dict] = []

    for line_idx, source_file, row in all_rows:
        user_id = str((row.get("extra_info") or {}).get("user_id") or "")
        if user_id in train_set:
            ep = _row_to_episode(
                line_idx, row,
                dataset="perma", split="train", first_chunk_only=False,
            )
            ep_extra = ep[4]
            ep_extra["perma_source_file"] = source_file
            train_eps.append(ep)
        elif user_id in test_users:
            extra = _extra_from_mcq_jsonl_row(
                row, dataset="perma", split="test", line_idx=line_idx, first_chunk_only=False,
            )
            extra["perma_source_file"] = source_file
            test_records.append({
                "prompt": row.get("prompt"),
                "context": row.get("context"),
                "reward_model": row.get("reward_model"),
                "data_source": row.get("data_source") or "personamem",
                "extra_info": {**dict(row.get("extra_info") or {}), **extra},
            })

    logger.info(
        "Perma: %d train episodes (%s) + %d test rows (%s)",
        len(train_eps), ",".join(sorted(train_set)),
        len(test_records), ",".join(test_users),
    )
    return train_eps, test_records


def write_jsonl_records(records: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info("Wrote %d rows -> %s", len(records), path)


def build_multi_dataset_episodes(
    datasets: list[str],
    *,
    processed_dir: str,
    personamem_kwargs: dict[str, Any],
    prefeval_explicit_jsonl: str,
    prefeval_implicit_jsonl: str,
    prefeval_train_size: int = 200,
    prefeval_test_size: int = 800,
    perma_train_users: tuple[str, ...] | list[str] = DEFAULT_PERMA_TRAIN_USERS,
) -> tuple[list[EpisodeWithMeta], dict[str, list[dict]], dict]:
    """Collect train episodes and per-dataset test JSONL records."""
    train_episodes: list[EpisodeWithMeta] = []
    test_by_name: dict[str, list[dict]] = {}
    manifest: dict[str, Any] = {"datasets": datasets, "splits": {}}

    if "personamem" in datasets:
        from data_prep.prepare_opsdm_personamem import build_curriculum_episode_list

        episodes, pm_manifest = build_curriculum_episode_list(**personamem_kwargs)
        # build_curriculum_episode_list returns messages not turns; convert below in caller
        # Store as special marker - actually it returns (line_idx, ctx_id, messages, tier, extra)
        # We need to handle messages vs turns in the orchestrator
        manifest["personamem"] = pm_manifest
        manifest["splits"]["personamem"] = {
            "train_episodes": len(episodes),
            "test_jsonl": "personamem_curriculum_test_128k.jsonl (external)",
        }
        train_episodes.extend([
            (line_idx, ctx_id, messages, tier, extra)
            for line_idx, ctx_id, messages, tier, extra in episodes
        ])

    if "prefeval_explicit" in datasets:
        train_pe, test_pe = load_prefeval_split(
            prefeval_explicit_jsonl,
            dataset="prefeval_explicit",
            train_size=prefeval_train_size,
            test_size=prefeval_test_size,
        )
        train_episodes.extend(train_pe)
        test_by_name["prefeval_explicit_test"] = test_pe
        manifest["splits"]["prefeval_explicit"] = {
            "train_episodes": len(train_pe),
            "test_rows": len(test_pe),
            "first_chunk_only": True,
            "source": prefeval_explicit_jsonl,
        }

    if "prefeval_implicit" in datasets:
        train_pi, test_pi = load_prefeval_split(
            prefeval_implicit_jsonl,
            dataset="prefeval_implicit",
            train_size=prefeval_train_size,
            test_size=prefeval_test_size,
        )
        train_episodes.extend(train_pi)
        test_by_name["prefeval_implicit_test"] = test_pi
        manifest["splits"]["prefeval_implicit"] = {
            "train_episodes": len(train_pi),
            "test_rows": len(test_pi),
            "first_chunk_only": True,
            "source": prefeval_implicit_jsonl,
        }

    if "perma" in datasets:
        train_pr, test_pr = load_perma_split(
            processed_dir,
            train_users=perma_train_users,
        )
        train_episodes.extend(train_pr)
        test_by_name["perma_test"] = test_pr
        manifest["splits"]["perma"] = {
            "train_episodes": len(train_pr),
            "test_rows": len(test_pr),
            "train_users": list(perma_train_users),
            "first_chunk_only": False,
        }

    manifest["n_train_episodes"] = len(train_episodes)
    return train_episodes, test_by_name, manifest
