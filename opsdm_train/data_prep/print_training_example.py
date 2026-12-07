#!/usr/bin/env python3
"""Print one OPSDM training sample (memory-bank retrieval) for manual inspection.

Usage::

  cd opsdm_train && PYTHONPATH="$(pwd):$(pwd)/src" python data_prep/print_training_example.py
"""

from __future__ import annotations

import json
import os
import textwrap

from harnesses.memory.harness import assemble_teacher_harness, build_teacher_user_content
from harnesses.memory.prompts import format_student_user_prompt
from data_prep.opsdm_memory import MemoryBank, parse_memory_operations
from data_prep.opsdm_context import (
    EMPTY_RETRIEVED_CONTEXT,
    join_chunk_turn_texts,
    pack_turns_into_chunks,
    split_context_to_turns,
)

# Minimal synthetic episode (3 user–assistant turns → 2 chunks if chunk_tokens small)
SYNTHETIC_CONTEXT = """
User: I used to hate black coffee.
Assistant: Many people start with sweeter drinks.

User: I started drinking Americano every morning for fat loss.
Assistant: Black coffee can support that goal.

User: Please recommend a breakfast drink tomorrow.
Assistant: I can suggest options based on your preferences.
""".strip()

CHUNK_TOKENS = 12  # tiny budget → multiple chunks to demo memory-bank retrieval
TOP_K = 10
SIM_THRESHOLD = 0.2

# Mock teacher ops per chunk (offline; real prep uses Qwen3-32B vLLM)
MOCK_TEACHER_OPS = [
    textwrap.dedent("""
        <memory_operations>
        <CREATE>
          User previously disliked black coffee but may be changing habits.
        </CREATE>
        </memory_operations>
    """).strip(),
    textwrap.dedent("""
        <memory_operations>
        <UPDATE target_id="001">
          User drinks black Americano every morning for fat loss.
        </UPDATE>
        </memory_operations>
    """).strip(),
]


def _mock_encode(texts: list[str]):
    """Deterministic pseudo-embeddings for offline demo (not for training)."""
    import numpy as np

    out = []
    for t in texts:
        rng = np.random.RandomState(abs(hash(t)) % (2**31))
        v = rng.randn(64).astype(np.float32)
        v = v / (np.linalg.norm(v) + 1e-8)
        out.append(v)
    return np.stack(out) if out else np.zeros((0, 64), dtype=np.float32)


def main():
    try:
        from data_prep.embeddings import load_bge_m3_embedder
        encode = load_bge_m3_embedder(os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3"))
        embedder_note = "BAAI/bge-m3 (FlagEmbedding)"
    except Exception as exc:
        encode = _mock_encode
        embedder_note = f"mock vectors (BGE unavailable: {exc})"

    turns = split_context_to_turns(SYNTHETIC_CONTEXT)
    count_tokens = lambda t: max(1, len(t) // 4)
    chunk_groups = pack_turns_into_chunks(
        turns, count_tokens, max_tokens=CHUNK_TOKENS, soft_overflow_tokens=512,
    )
    chunk_texts = [
        join_chunk_turn_texts(turns, ti, count_tokens, max_turn_tokens=CHUNK_TOKENS)
        for ti in chunk_groups
    ]
    chunk_embs = encode(chunk_texts) if chunk_texts else []

    bank = MemoryBank()

    print("=" * 72)
    print("OPSDM training I/O example (memory-bank pipeline)")
    print(f"  embedder: {embedder_note}")
    print(f"  retrieval: memory bank (BGE top-{TOP_K}, cosine >= {SIM_THRESHOLD})")
    print(f"  teacher: mock XML ops (data prep uses Qwen3-32B @ vLLM)")
    print(f"  turns: {len(turns)}, chunks: {len(chunk_groups)}")
    print("=" * 72)

    for chunk_idx, turn_indices in enumerate(chunk_groups):
        chunk_text = chunk_texts[chunk_idx]
        query_emb = chunk_embs[chunk_idx]

        retrieved_indices, scores, retrieved_context = bank.retrieve(
            query_emb, encode, k=TOP_K, similarity_threshold=SIM_THRESHOLD,
        )
        student_user = format_student_user_prompt(
            "flat",
            retrieved_context=retrieved_context,
            chunk_text=chunk_text,
        )

        teacher_ops = MOCK_TEACHER_OPS[min(chunk_idx, len(MOCK_TEACHER_OPS) - 1)]
        bank_size_before = len(bank.entries)
        n_ops = bank.apply_operations(parse_memory_operations(teacher_ops))

        print(f"\n### Chunk {chunk_idx} (turns in chunk: {turn_indices})")
        print(f"memory bank size before ops: {bank_size_before}")
        print(f"retrieved memory indices: {retrieved_indices}  scores: {[round(s, 3) for s in scores]}")
        print(f"retrieved_context placeholder? {retrieved_context == EMPTY_RETRIEVED_CONTEXT!r}")

        print("\n--- TRAINING INPUT (Student prompt → parquet `prompt`) ---")
        print(student_user)

        print("\n--- TEACHER LABEL (Qwen3-32B in prepare; mock here) ---")
        print(teacher_ops)
        print(f"applied {n_ops} op(s); bank size now {len(bank.entries)}")

        fake_student_out = teacher_ops  # on-policy student would match distribution

        print("\n--- ON-POLICY ROLLOUT OUTPUT (Student sample) ---")
        print(fake_student_out)

        harness_xml = assemble_teacher_harness(
            student_ops=fake_student_out,
            extraction_verify=(
                '{"verdict": "revise", "rationale": "Draft should reflect new Americano habit '
                'and fat-loss goal.", "required_fixes": ["UPDATE target_id for coffee '
                'preference with Americano + fat loss."]}'
            ),
        )
        teacher_user = build_teacher_user_content(student_user, harness_xml)

        print("\n--- TEACHER PROMPT (Student input + privileged harness only) ---")
        print(teacher_user)

        print("\n--- KL TARGET ---")
        print("Same token sequence as Student rollout; loss_mask=1 only inside <memory_operations>.")

        record = {
            "data_source": "opsdm_personamem",
            "prompt": [{"role": "user", "content": student_user}],
            "extra_info": {
                "chunk_idx": chunk_idx,
                "chunk_text": chunk_text,
                "retrieved_context": retrieved_context,
                "retrieval_source": "memory_bank",
                "retrieved_memory_indices": retrieved_indices,
                "retrieved_memory_scores": scores,
                "memory_bank_size_before": bank_size_before,
                "memory_bank_size_after": len(bank.entries),
                "similarity_threshold": SIM_THRESHOLD,
            },
        }
        print("\n--- PARQUET ROW (JSON sketch) ---")
        print(json.dumps(record, ensure_ascii=False, indent=2)[:4000])

    print("\n" + "=" * 72)


if __name__ == "__main__":
    main()
