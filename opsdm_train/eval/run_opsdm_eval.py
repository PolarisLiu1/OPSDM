"""PersonaMem eval for OPSDM (4096-token chunks). Copied from MemAgent run_eval; do not edit baselines/run_eval.py.

Run from repo root (HTTP vLLM server)::

  cd opsdm_train
  export PYTHONPATH="$(pwd):$(pwd)/src:$PYTHONPATH"
  python eval/run_opsdm_eval.py \\
    --data ../MemAgent-mine/data/processed/personamem_curriculum_test.jsonl \\
    --tokenizer Qwen/Qwen2.5-7B-Instruct \\
    --llm-base-url http://127.0.0.1:8000/v1 \\
    --llm-model Qwen2.5-7B-Instruct \\
    --limit 1 --print-io
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

_EVAL_DIR = Path(__file__).resolve().parent
_TRAIN_ROOT = _EVAL_DIR.parent
if str(_TRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRAIN_ROOT))
if str(_TRAIN_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_TRAIN_ROOT / "src"))

from harnesses.memory.config import HARNESS_TEMPERATURE
from data_prep.opsdm_context import (
    DEFAULT_CHUNK_SOFT_OVERFLOW,
    make_count_tokens_fn,
)
from data_prep.embeddings import load_bge_m3_embedder
from eval.context_resolve import add_shared_context_cli_args, default_memagent_data_paths
from eval.memory_writer import MemWriterConfig, resolve_writer_endpoints
from eval.opsdm_runner import run_opsdm
from eval.schema import iter_jsonl
from eval.scoring import score_sample

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="OPSDM PersonaMem eval (chunk-based memory)")
    p.add_argument("--data", required=True, help="Processed PersonaMem JSONL (test)")
    p.add_argument("--out", default="", help="Output JSONL path")
    p.add_argument("--tokenizer", required=True)
    p.add_argument(
        "--llm-base-url",
        required=True,
        help="vLLM URL for chunk <memory_operations>",
    )
    p.add_argument(
        "--llm-model",
        required=True,
        help="Model id for memorization chunks (served name on vLLM)",
    )
    p.add_argument(
        "--eval-method",
        choices=("opsdm", "icl"),
        default=os.environ.get("OPSDM_EVAL_METHOD", "opsdm"),
        help="Evaluation method: opsdm (default memory-bank pipeline) or icl "
        "(student eval with an in-context JSON example in the chunk prompt).",
    )
    p.add_argument(
        "--icl-example",
        default=os.environ.get("OPSDM_ICL_EXAMPLE", ""),
        help="In-context example text for --eval-method=icl.",
    )
    p.add_argument(
        "--mem-mode",
        choices=("student", "teacher", "teacher_full_harness", "teacher_data_prep"),
        default=os.environ.get("OPSDM_MEM_MODE", "student"),
        help="Chunk memory writer mode.",
    )
    p.add_argument("--draft-llm-base-url", default=os.environ.get("DRAFT_LLM_BASE_URL", ""))
    p.add_argument("--draft-llm-model", default=os.environ.get("DRAFT_LLM_MODEL", ""))
    p.add_argument("--harness-llm-base-url", default=os.environ.get("HARNESS_LLM_BASE_URL", ""))
    p.add_argument("--harness-llm-model", default=os.environ.get("HARNESS_LLM_MODEL", ""))
    p.add_argument(
        "--harness-temperature",
        type=float,
        default=float(os.environ.get("HARNESS_TEMPERATURE", str(HARNESS_TEMPERATURE))),
    )
    p.add_argument("--teacher-llm-base-url", default=os.environ.get("TEACHER_LLM_BASE_URL", ""))
    p.add_argument("--teacher-llm-model", default=os.environ.get("TEACHER_LLM_MODEL", ""))
    p.add_argument(
        "--student-enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("STUDENT_ENABLE_THINKING", os.environ.get("ENABLE_THINKING", "false")).lower()
        in ("1", "true", "yes"),
    )
    p.add_argument(
        "--teacher-enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("TEACHER_ENABLE_THINKING", "true").lower() in ("1", "true", "yes"),
    )
    p.add_argument("--answer-llm-base-url", default="")
    p.add_argument(
        "--answer-llm-model",
        default="",
        help="Model id for final MCQ; default = --llm-model",
    )
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--answer-api-key", default="")
    p.add_argument("--final-memory-top-k", type=int, default=10)
    p.add_argument(
        "--final-score-margin",
        type=float,
        default=float(os.environ.get("FINAL_SCORE_MARGIN", "0")),
        help="Final MCQ retrieval: keep entries within top1_score - margin (strongly "
        "relevant), then cap at --final-memory-top-k. Set <=0 to fall back to "
        "--similarity-threshold cutoff. Default 0.03.",
    )
    p.add_argument("--chunk-tokens", type=int, default=2048)
    p.add_argument("--chunk-soft-overflow", type=int, default=DEFAULT_CHUNK_SOFT_OVERFLOW)
    add_shared_context_cli_args(p, defaults=default_memagent_data_paths(train_root=_TRAIN_ROOT))
    p.add_argument("--retrieval-top-k", type=int, default=10)
    p.add_argument("--per-query-top-k", type=int, default=int(os.environ.get("PER_QUERY_TOP_K", "2")))
    p.add_argument("--similarity-threshold", type=float, default=0.3)
    p.add_argument("--embedding-model", default="BAAI/bge-m3")
    p.add_argument(
        "--embedding-fp16",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("EMBEDDING_FP16", "true").lower() in ("1", "true", "yes"),
        help="BGE-M3 encode in fp16 (default on). Use --no-embedding-fp16 for fp32 "
        "(slower, usually more numerically stable across runs).",
    )
    p.add_argument(
        "--memory-schema",
        choices=("flat", "structured"),
        default=os.environ.get("OPSDM_MEMORY_SCHEMA", "structured"),
    )
    p.add_argument("--max-memorization-tokens", type=int, default=2048)
    p.add_argument("--max-tokens-answer", type=int, default=512)
    p.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Temperature for memory-writer LLM calls (student/teacher draft).",
    )
    p.add_argument(
        "--answer-temperature",
        type=float,
        default=None,
        help="Temperature for final MCQ answer LLM only. "
        "Default: same as --temperature.",
    )
    p.add_argument(
        "--answer-enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Thinking for the final MCQ answer model only. "
        "Default: follow the memory student's thinking flag.",
    )
    p.add_argument(
        "--llm-seed",
        type=int,
        default=int(os.environ.get("VLLM_SEED", os.environ.get("LLM_SEED", "3407"))),
        help="Seed forwarded to vLLM OpenAI API for mem / answer / harness calls "
        "(default 42). Use -1 to omit seed.",
    )
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--print-io", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--print-io-max-chars", type=int, default=8000)
    p.add_argument("--max-workers", type=int, default=1)
    p.add_argument(
        "--no-memory",
        action="store_true",
        help="Skip context ingestion and the memory model. Final MCQ memory is "
        "fixed to the empty-retrieval text.",
    )
    args = p.parse_args(argv)
    llm_seed = None if args.llm_seed < 0 else int(args.llm_seed)

    if args.eval_method == "icl" and args.mem_mode != "student":
        logger.warning("--eval-method=icl forces --mem-mode=student (was %s)", args.mem_mode)
        args.mem_mode = "student"
    if args.eval_method == "icl" and not args.icl_example.strip():
        from harnesses.memory.prompts import DEFAULT_ICL_EXAMPLE

        if DEFAULT_ICL_EXAMPLE.strip():
            logger.info(
                "--eval-method=icl with empty --icl-example; using DEFAULT_ICL_EXAMPLE (%d chars)",
                len(DEFAULT_ICL_EXAMPLE),
            )
        else:
            logger.warning("--eval-method=icl with empty --icl-example and empty DEFAULT_ICL_EXAMPLE")
    if args.max_workers < 1:
        args.max_workers = 1
    if args.print_io and args.max_workers > 1:
        logger.warning("--print-io with --max-workers > 1 may interleave I/O across samples.")

    answer_base_url = args.answer_llm_base_url.strip() or args.llm_base_url
    answer_model = args.answer_llm_model.strip() or args.llm_model
    answer_api_key = args.answer_api_key.strip() or args.api_key
    if not args.answer_llm_model.strip() and not args.answer_llm_base_url.strip():
        logger.warning(
            "Final MCQ answering uses the same model as memory ingestion. "
            "Consider --answer-llm-model / --answer-llm-base-url for an instruct model.",
        )
    if args.mem_mode != "student" and args.max_workers > 1:
        logger.warning("--mem-mode=%s with --max-workers > 1; prefer --max-workers 1.", args.mem_mode)

    mem_writer = resolve_writer_endpoints(MemWriterConfig(
        mode=args.mem_mode,
        mem_base_url=args.llm_base_url,
        mem_api_key=args.api_key,
        mem_model=args.llm_model,
        draft_base_url=args.draft_llm_base_url.strip(),
        draft_model=args.draft_llm_model.strip(),
        harness_base_url=args.harness_llm_base_url.strip(),
        harness_model=args.harness_llm_model.strip(),
        harness_temperature=args.harness_temperature,
        teacher_base_url=args.teacher_llm_base_url.strip(),
        teacher_model=args.teacher_llm_model.strip(),
        max_mem_tokens=args.max_memorization_tokens,
        temperature=args.temperature,
        seed=llm_seed,
        student_enable_thinking=args.student_enable_thinking,
        teacher_enable_thinking=args.teacher_enable_thinking,
    ))

    data_path = Path(args.data).resolve()
    stem = data_path.stem
    out_suffix = "" if args.mem_mode == "student" else f"_{args.mem_mode}"
    if args.eval_method == "icl":
        out_suffix = "_icl" + out_suffix
    out_path = Path(args.out) if args.out else _TRAIN_ROOT / "eval_outputs" / f"opsdm{out_suffix}_{stem}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done: set[int] = set()
    if args.resume and out_path.is_file():
        with out_path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    o = json.loads(line)
                    if isinstance(o.get("line_idx"), int):
                        done.add(o["line_idx"])
                except json.JSONDecodeError:
                    pass

    count_tokens = make_count_tokens_fn(args.tokenizer)
    logger.info(
        "Chunk packing: %d tokens + soft %d (tokenizer=%s)",
        args.chunk_tokens,
        args.chunk_soft_overflow,
        args.tokenizer,
    )
    logger.info("Turn resolution: contexts_32k=%s contexts_128k=%s", args.contexts_jsonl, args.contexts_128k_jsonl)

    rows = list(iter_jsonl(data_path))
    if args.limit > 0:
        rows = rows[: args.limit]

    pending = [(line_idx, sample) for line_idx, sample in enumerate(rows) if line_idx not in done]
    n_dataset = len(rows)
    n_skip = n_dataset - len(pending)

    if not pending:
        logger.info("Nothing to run (%d in dataset, %d already done).", n_dataset, n_skip)
        return 0

    encode_threadsafe = None
    if not args.no_memory:
        encode = load_bge_m3_embedder(args.embedding_model, use_fp16=args.embedding_fp16)
        encode_lock = threading.Lock()

        def encode_threadsafe(texts: list[str]):
            with encode_lock:
                return encode(texts)

    logger.info("Evaluating %d sample(s) (%d in dataset, %d skipped by --resume).", len(pending), n_dataset, n_skip)
    logger.info("Sample concurrency: max_workers=%d", args.max_workers)
    logger.info("LLM mem_url=%s", args.llm_base_url)
    logger.info("LLM seed=%s", llm_seed if llm_seed is not None else "<omitted>")
    logger.info(
        "temperature: mem=%.3f answer=%s",
        args.temperature,
        f"{args.answer_temperature:.3f}" if args.answer_temperature is not None else f"{args.temperature:.3f} (same as mem)",
    )
    logger.info("Embedding: model=%s fp16=%s", args.embedding_model, args.embedding_fp16)
    if args.final_score_margin and args.final_score_margin > 0:
        final_sel = f"top1-margin={args.final_score_margin} cap_top_k={args.final_memory_top_k}"
    else:
        final_sel = f"threshold={args.similarity_threshold} top_k={args.final_memory_top_k}"
    logger.info(
        "Chunk retrieval: per_query_top_k=%d merged_top_k=%d threshold=%.2f | Final MCQ: %s",
        args.per_query_top_k,
        args.retrieval_top_k,
        args.similarity_threshold,
        final_sel,
    )
    logger.info("Eval method=%s icl_example_len=%d", args.eval_method, len(args.icl_example or ""))
    logger.info(
        "Mem mode=%s student=%s draft=%s harness=%s teacher=%s",
        mem_writer.mode,
        mem_writer.mem_model,
        mem_writer.draft_model if mem_writer.mode == "teacher_full_harness" else "-",
        mem_writer.harness_model if mem_writer.mode.startswith("teacher") else "-",
        mem_writer.teacher_model if mem_writer.mode != "student" else mem_writer.mem_model,
    )
    logger.info(
        "enable_thinking: student=%s teacher=%s answer=%s",
        mem_writer.student_enable_thinking,
        mem_writer.teacher_enable_thinking,
        args.answer_enable_thinking if args.answer_enable_thinking is not None else mem_writer.student_enable_thinking,
    )
    if args.no_memory:
        logger.info("No-memory eval: context is not ingested; final memory is the empty-retrieval text")

    def _run_one(line_idx: int, sample) -> dict:
        sample_label = f"line={line_idx} index={sample.index}"
        rec = {
            "line_idx": line_idx,
            "index": sample.index,
            "method": "opsdm:no_memory" if args.no_memory else (
                f"icl:{mem_writer.mode}" if args.eval_method == "icl" else f"opsdm:{mem_writer.mode}"
            ),
            "eval_method": "no_memory" if args.no_memory else args.eval_method,
            "mem_mode": "no_memory" if args.no_memory else mem_writer.mode,
            "ground_truth": sample.ground_truth,
            "metric_kind": sample.metric_kind,
        }
        try:
            result = run_opsdm(
                sample,
                count_tokens_fn=count_tokens,
                chunk_tokens=args.chunk_tokens,
                chunk_soft_overflow=args.chunk_soft_overflow,
                retrieval_top_k=args.retrieval_top_k,
                per_query_top_k=args.per_query_top_k,
                similarity_threshold=args.similarity_threshold,
                embedding_model=args.embedding_model,
                mem_base_url=args.llm_base_url,
                mem_api_key=args.api_key,
                mem_model=args.llm_model,
                answer_base_url=answer_base_url,
                answer_api_key=answer_api_key,
                answer_model=answer_model,
                final_memory_top_k=args.final_memory_top_k,
                final_score_margin=args.final_score_margin,
                max_mem_tokens=args.max_memorization_tokens,
                max_answer_tokens=args.max_tokens_answer,
                temperature=args.temperature,
                answer_temperature=args.answer_temperature,
                print_io=args.print_io,
                print_io_max_chars=args.print_io_max_chars,
                sample_label=sample_label,
                llm_seed=llm_seed,
                contexts_32k=args.contexts_jsonl,
                contexts_128k=args.contexts_128k_jsonl,
                questions_32k_csv=args.questions_32k_csv,
                questions_128k_csv=args.questions_128k_csv,
                memory_schema=args.memory_schema,
                encode_fn=encode_threadsafe,
                mem_writer=mem_writer,
                icl_example=args.icl_example,
                use_icl=args.eval_method == "icl",
                answer_enable_thinking=args.answer_enable_thinking,
                skip_memory=args.no_memory,
            )
            correct = score_sample(
                result.prediction, sample.ground_truths, sample.metric_kind, sample.options,
            )
            rec.update({
                "prediction_raw": result.prediction,
                "correct": correct,
                "num_chunks": result.num_chunks,
                "mem_llm_model": (
                    "" if args.no_memory else (
                        mem_writer.teacher_model if mem_writer.mode != "student" else mem_writer.mem_model
                    )
                ),
                "draft_llm_model": mem_writer.draft_model,
                "harness_llm_model": mem_writer.harness_model,
                "answer_llm_model": answer_model,
                "embedding_model": args.embedding_model,
                "memory_schema": args.memory_schema,
                "memory_excerpt": result.memory_snapshot[:2000],
                "memory_excerpt_full": result.memory_snapshot_full[:2000],
                "final_retrieved_indices": result.final_retrieved_indices,
                "final_retrieved_scores": result.final_retrieved_scores,
                "final_retrieved_token_count": result.final_retrieved_token_count,
                "final_search_latency_ms": result.final_search_latency_ms,
                "chunk_log": result.chunk_log,
                "duration_ms": result.duration_ms,
            })
        except Exception as exc:
            logger.exception("line_idx=%s failed: %s", line_idx, exc)
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["correct"] = False
        return rec

    n_ok = n_total = 0
    sum_final_search_latency_ms = 0.0
    sum_final_retrieved_token_count = 0.0
    n_with_final_stats = 0
    with out_path.open("a", encoding="utf-8") as out_f:
        pbar = tqdm(total=len(pending), desc="opsdm eval", unit="sample", dynamic_ncols=True)

        def _consume(rec_iter):
            nonlocal n_ok, n_total, sum_final_search_latency_ms, sum_final_retrieved_token_count, n_with_final_stats
            for rec in rec_iter:
                n_total += 1
                if rec.get("correct") is True:
                    n_ok += 1
                if "final_search_latency_ms" in rec and "final_retrieved_token_count" in rec:
                    sum_final_search_latency_ms += float(rec["final_search_latency_ms"])
                    sum_final_retrieved_token_count += float(rec["final_retrieved_token_count"])
                    n_with_final_stats += 1
                acc = (n_ok / n_total) if n_total else 0.0
                pbar.update(1)
                pbar.set_postfix(ok=n_ok, run=f"{n_total}/{len(pending)}", acc=f"{acc:.1%}", refresh=False)
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()

        try:
            if args.max_workers == 1:
                _consume(_run_one(line_idx, sample) for line_idx, sample in pending)
            else:
                with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
                    futures = [pool.submit(_run_one, line_idx, sample) for line_idx, sample in pending]
                    _consume(fut.result() for fut in as_completed(futures))
        finally:
            pbar.close()

    acc = (n_ok / n_total) if n_total else 0.0
    avg_final_search_latency_ms = (
        sum_final_search_latency_ms / n_with_final_stats if n_with_final_stats else 0.0
    )
    avg_final_retrieved_token_count = (
        sum_final_retrieved_token_count / n_with_final_stats if n_with_final_stats else 0.0
    )
    logger.info("This run: %d / %d correct = %.4f (dataset=%d, skipped=%d)", n_ok, n_total, acc, n_dataset, n_skip)
    logger.info(
        "Final retrieval avg: latency_ms=%.2f tokens=%.2f (n=%d)",
        avg_final_search_latency_ms,
        avg_final_retrieved_token_count,
        n_with_final_stats,
    )
    print(
        f"Final retrieval avg: latency_ms={avg_final_search_latency_ms:.2f} "
        f"tokens={avg_final_retrieved_token_count:.2f} (n={n_with_final_stats})",
        flush=True,
    )
    summary = out_path.with_suffix(".summary.json")
    summary.write_text(
        json.dumps({
            "method": "opsdm:no_memory" if args.no_memory else f"opsdm:{mem_writer.mode}",
            "mem_mode": "no_memory" if args.no_memory else mem_writer.mode,
            "data": str(data_path),
            "accuracy": acc,
            "n": n_total,
            "n_dataset": n_dataset,
            "n_skipped_resume": n_skip,
            "avg_final_search_latency_ms": avg_final_search_latency_ms,
            "avg_final_retrieved_token_count": avg_final_retrieved_token_count,
            "n_with_final_stats": n_with_final_stats,
            "mem_llm_model": "" if args.no_memory else mem_writer.mem_model,
            "draft_llm_model": mem_writer.draft_model,
            "harness_llm_model": mem_writer.harness_model,
            "teacher_llm_model": mem_writer.teacher_model,
        }, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
