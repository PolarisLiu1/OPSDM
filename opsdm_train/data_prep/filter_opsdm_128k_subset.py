#!/usr/bin/env python3
"""Filter an existing OPSDM PersonaMem parquet to all 32k + N sampled 128k contexts.

Use this when a full re-prep is expensive but you already have train.parquet with
``extra_info.context_tier`` / ``shared_context_id`` (e.g. 22×32k + 50×128k → keep
all 32k and only 30×128k).

Example
-------
    python -m data_prep.filter_opsdm_128k_subset \\
        --input data/opsdm_personamem_0623/train.parquet \\
        --manifest data/opsdm_personamem_0623/dataset_manifest.json \\
        --output-dir data/opsdm_personamem_0623_32k_plus_30x128k \\
        --sample-128k 30 \\
        --seed 42
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _context_id(ei: dict) -> str:
    return str(ei.get("shared_context_id") or ei.get("episode_id") or "")


def _tier(ei: dict) -> str:
    return str(ei.get("context_tier") or "").strip().lower()


def _ordered_128k_ids_from_manifest(manifest: dict) -> list[str]:
    pm = manifest.get("personamem") or {}
    ids = pm.get("sampled_128k_context_ids")
    if isinstance(ids, list) and ids:
        return [str(x) for x in ids]
    return []


def select_128k_ids(
    available_128k_ids: list[str],
    *,
    n: int,
    seed: int,
    mode: str,
    manifest_order: list[str] | None = None,
) -> list[str]:
    """Pick ``n`` 128k context ids.

    Modes
    -----
    prefix:
        Prefer the original prep order in ``sampled_128k_context_ids`` (first N).
        Falls back to sorted unique ids if manifest order is missing.
    resample:
        ``random.Random(seed).sample`` over available 128k ids (same API as
        ``sample_shared_context_episodes``, but operating on ids already in parquet).
    """
    avail = list(dict.fromkeys(available_128k_ids))  # stable unique
    if n <= 0:
        return []
    if n >= len(avail):
        logger.warning(
            "Requested %d 128k contexts but only %d available; keeping all.",
            n, len(avail),
        )
        return avail

    mode = (mode or "prefix").strip().lower()
    if mode == "prefix":
        order = [cid for cid in (manifest_order or []) if cid in set(avail)]
        if len(order) < n:
            # Append remaining available ids in first-seen order
            seen = set(order)
            order.extend(cid for cid in avail if cid not in seen)
        chosen = order[:n]
        logger.info("Selected %d 128k ids via prefix (seed unused for selection).", len(chosen))
        return chosen

    if mode == "resample":
        rng = random.Random(seed)
        chosen = rng.sample(avail, n)
        logger.info("Selected %d 128k ids via resample (seed=%d).", len(chosen), seed)
        return chosen

    raise ValueError(f"Unknown mode={mode!r}; expected 'prefix' or 'resample'")


def filter_dataframe(
    df: pd.DataFrame,
    keep_128k_ids: set[str],
) -> pd.DataFrame:
    mask = []
    for ei in df["extra_info"]:
        tier = _tier(ei)
        cid = _context_id(ei)
        if tier == "32k":
            mask.append(True)
        elif tier == "128k":
            mask.append(cid in keep_128k_ids)
        else:
            # Unknown tier: keep (should be rare)
            mask.append(True)
    return df.loc[mask].reset_index(drop=True)


def summarize(df: pd.DataFrame) -> dict:
    by_tier: dict[str, set[str]] = defaultdict(set)
    chunks = defaultdict(int)
    for ei in df["extra_info"]:
        t = _tier(ei) or "unknown"
        by_tier[t].add(_context_id(ei))
        chunks[t] += 1
    return {
        "n_rows": int(len(df)),
        "n_contexts": {k: len(v) for k, v in sorted(by_tier.items())},
        "n_chunks": dict(chunks),
        "context_ids": {k: sorted(v) for k, v in sorted(by_tier.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--input",
        required=True,
        help="Source train.parquet (e.g. data/opsdm_personamem_0623/train.parquet)",
    )
    ap.add_argument(
        "--manifest",
        default="",
        help="Optional dataset_manifest.json (used for prefix order of 128k ids).",
    )
    ap.add_argument(
        "--output-dir",
        required=True,
        help="Directory for new train.parquet + dataset_manifest.json",
    )
    ap.add_argument("--sample-128k", type=int, default=30, help="Number of 128k contexts to keep (default 30).")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for --mode resample (default 42).")
    ap.add_argument(
        "--mode",
        choices=("prefix", "resample"),
        default="prefix",
        help="How to choose which 128k contexts to keep. "
             "'prefix' = first N of original sampled_128k_context_ids (recommended). "
             "'resample' = Random(seed).sample over 128k ids present in parquet.",
    )
    args = ap.parse_args()

    in_path = Path(args.input).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading %s ...", in_path)
    df = pd.read_parquet(in_path)
    if "extra_info" not in df.columns:
        raise SystemExit("parquet missing extra_info column")

    before = summarize(df)
    logger.info(
        "Before: %d rows | contexts=%s | chunks=%s",
        before["n_rows"], before["n_contexts"], before["n_chunks"],
    )

    avail_128k: list[str] = []
    seen = set()
    for ei in df["extra_info"]:
        if _tier(ei) != "128k":
            continue
        cid = _context_id(ei)
        if cid and cid not in seen:
            seen.add(cid)
            avail_128k.append(cid)

    manifest: dict = {}
    man_path = Path(args.manifest).resolve() if args.manifest else in_path.parent / "dataset_manifest.json"
    if man_path.is_file():
        with open(man_path) as f:
            manifest = json.load(f)
        logger.info("Loaded manifest %s", man_path)
    else:
        logger.warning("Manifest not found at %s; prefix mode will use parquet order.", man_path)

    manifest_order = _ordered_128k_ids_from_manifest(manifest)
    keep_128k = select_128k_ids(
        avail_128k,
        n=args.sample_128k,
        seed=args.seed,
        mode=args.mode,
        manifest_order=manifest_order,
    )
    keep_set = set(keep_128k)

    out_df = filter_dataframe(df, keep_set)
    after = summarize(out_df)
    logger.info(
        "After:  %d rows | contexts=%s | chunks=%s",
        after["n_rows"], after["n_contexts"], after["n_chunks"],
    )

    out_parquet = out_dir / "train.parquet"
    out_df.to_parquet(out_parquet, index=False)
    logger.info("Wrote %s (%.1f MB)", out_parquet, out_parquet.stat().st_size / 1e6)

    # Update / write manifest
    new_manifest = dict(manifest) if manifest else {}
    pm = dict(new_manifest.get("personamem") or {})
    pm["sampled_128k_context_ids"] = keep_128k
    pm["n_episodes"] = sum(after["n_contexts"].values())
    pm["n_curriculum_train"] = pm.get("n_curriculum_train", after["n_contexts"].get("32k", 0))
    pm["sample_128k_seed"] = args.seed
    pm["filter_from"] = str(in_path)
    pm["filter_sample_128k"] = args.sample_128k
    pm["filter_mode"] = args.mode
    pm["filter_stats"] = {
        "before": {k: before[k] for k in ("n_rows", "n_contexts", "n_chunks")},
        "after": {k: after[k] for k in ("n_rows", "n_contexts", "n_chunks")},
    }
    new_manifest["personamem"] = pm
    new_manifest["n_train_episodes"] = pm["n_episodes"]
    new_manifest["filter_note"] = (
        f"Filtered from {in_path.name}: keep all 32k + {args.sample_128k}×128k "
        f"(mode={args.mode}, seed={args.seed})"
    )

    out_manifest = out_dir / "dataset_manifest.json"
    with open(out_manifest, "w") as f:
        json.dump(new_manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")
    logger.info("Wrote %s", out_manifest)

    # Small sidecar for quick inspection
    summary_path = out_dir / "filter_summary.json"
    with open(summary_path, "w") as f:
        json.dump(
            {
                "input": str(in_path),
                "output_dir": str(out_dir),
                "sample_128k": args.sample_128k,
                "mode": args.mode,
                "seed": args.seed,
                "kept_128k_ids": keep_128k,
                "before": {k: before[k] for k in ("n_rows", "n_contexts", "n_chunks")},
                "after": {k: after[k] for k in ("n_rows", "n_contexts", "n_chunks")},
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
        f.write("\n")
    logger.info("Done. Point TRAIN_FILE to %s", out_parquet)


if __name__ == "__main__":
    main()
