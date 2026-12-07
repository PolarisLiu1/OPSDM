#!/usr/bin/env bash
# Paper evaluation for one memory writer.
# Every split uses the same similarity threshold for chunk writes and final retrieval.
# PersonaMem 128K is the first 150 rows of the 500-row curriculum.
# The answer model is a separate frozen Qwen2.5-7B-Instruct server.
# Tokenization uses the base Qwen3-4B tokenizer, not the trained writer.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${TRAIN_ROOT}/.." && pwd)"
DATA_DIR="${REPO_ROOT}/data/processed"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/eval_outputs/paper}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/logs/paper_eval}"

WRITER_MODEL=${WRITER_MODEL:?Set WRITER_MODEL to the memory-writer checkpoint}
ANSWER_MODEL=${ANSWER_MODEL:?Set ANSWER_MODEL to Qwen2.5-7B-Instruct}
TOKENIZER=${TOKENIZER:?Set TOKENIZER to the base Qwen3-4B tokenizer}
EMBEDDING_MODEL=${EMBEDDING_MODEL:?Set EMBEDDING_MODEL to BGE-M3}
RUN_NAME=${RUN_NAME:-paper}

WRITER_PORT=${WRITER_PORT:-8199}
ANSWER_PORT=${ANSWER_PORT:-8499}
WRITER_GPU=${WRITER_GPU:-0}
ANSWER_GPU=${ANSWER_GPU:-1}
EMBED_GPU=${EMBED_GPU:-2}
WRITER_GPU_MEM=${WRITER_GPU_MEM:-0.80}
ANSWER_GPU_MEM=${ANSWER_GPU_MEM:-0.80}
START_SERVERS=${START_SERVERS:-1}
MAX_WORKERS=${MAX_WORKERS:-8}
SIMILARITY_THRESHOLD=${SIMILARITY_THRESHOLD:-0.3}

mkdir -p "$OUT_DIR" "$LOG_DIR"
export PYTHONPATH="${TRAIN_ROOT}:${PYTHONPATH:-}"
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
cd "$TRAIN_ROOT"

for need in \
  "$WRITER_MODEL/config.json" \
  "$ANSWER_MODEL/config.json" \
  "$TOKENIZER/config.json" \
  "$EMBEDDING_MODEL" \
  "$DATA_DIR/personamem_curriculum_test_32k.jsonl" \
  "$DATA_DIR/personamem_curriculum_test_128k.jsonl" \
  "$DATA_DIR/perma_user6_4_test_c.jsonl" \
  "$DATA_DIR/perma_user6_4_test_n.jsonl" \
  "$DATA_DIR/perma_user6_4_test_multi_c.jsonl" \
  "$DATA_DIR/perma_user6_4_test_multi_n.jsonl"
do
  if [ ! -e "$need" ]; then
    echo "missing ${need}" >&2
    exit 1
  fi
done

splits=(
  "personamem_32k|${DATA_DIR}/personamem_curriculum_test_32k.jsonl|0"
  "personamem_128k|${DATA_DIR}/personamem_curriculum_test_128k.jsonl|150"
  "perma_c|${DATA_DIR}/perma_user6_4_test_c.jsonl|0"
  "perma_n|${DATA_DIR}/perma_user6_4_test_n.jsonl|0"
  "perma_mc|${DATA_DIR}/perma_user6_4_test_multi_c.jsonl|0"
  "perma_mn|${DATA_DIR}/perma_user6_4_test_multi_n.jsonl|0"
)
for spec in "${splits[@]}"; do
  name="${spec%%|*}"
  out="${OUT_DIR}/${RUN_NAME}_${name}.jsonl"
  if [ -e "$out" ]; then
    echo "refusing: existing ${out}" >&2
    exit 1
  fi
done

writer_pid=""
answer_pid=""
cleanup() {
  if [ -n "$writer_pid" ]; then
    kill "$writer_pid" 2>/dev/null || true
  fi
  if [ -n "$answer_pid" ]; then
    kill "$answer_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT

wait_http() {
  local port=$1
  local i
  for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null; then
      return 0
    fi
    sleep 5
  done
  echo "vLLM on port ${port} did not become ready" >&2
  return 1
}

if [ "$START_SERVERS" = "1" ]; then
  common=(
    --host 127.0.0.1
    --tensor-parallel-size 1
    --override-generation-config '{"temperature":0,"top_p":1,"top_k":-1,"repetition_penalty":1.0}'
  )
  CUDA_VISIBLE_DEVICES="$WRITER_GPU" vllm serve "$WRITER_MODEL" \
    --port "$WRITER_PORT" --served-model-name opsdm \
    --gpu-memory-utilization "$WRITER_GPU_MEM" "${common[@]}" \
    > "${LOG_DIR}/vllm_writer.log" 2>&1 &
  writer_pid=$!
  CUDA_VISIBLE_DEVICES="$ANSWER_GPU" vllm serve "$ANSWER_MODEL" \
    --port "$ANSWER_PORT" --served-model-name answer \
    --gpu-memory-utilization "$ANSWER_GPU_MEM" "${common[@]}" \
    > "${LOG_DIR}/vllm_answer.log" 2>&1 &
  answer_pid=$!
  wait_http "$WRITER_PORT"
  wait_http "$ANSWER_PORT"
fi

run_one() {
  local name=$1
  local data=$2
  local limit=$3
  local out="${OUT_DIR}/${RUN_NAME}_${name}.jsonl"
  echo "eval ${name} limit=${limit} threshold=${SIMILARITY_THRESHOLD}"
  CUDA_VISIBLE_DEVICES="$EMBED_GPU" python eval/run_opsdm_eval.py \
    --data "$data" \
    --tokenizer "$TOKENIZER" \
    --embedding-model "$EMBEDDING_MODEL" \
    --llm-base-url "http://127.0.0.1:${WRITER_PORT}/v1" \
    --llm-model opsdm \
    --answer-llm-base-url "http://127.0.0.1:${ANSWER_PORT}/v1" \
    --answer-llm-model answer \
    --chunk-tokens 2048 \
    --chunk-soft-overflow 512 \
    --retrieval-top-k 10 \
    --per-query-top-k 2 \
    --final-memory-top-k 10 \
    --similarity-threshold "$SIMILARITY_THRESHOLD" \
    --final-score-margin 0 \
    --memory-schema structured \
    --max-workers "$MAX_WORKERS" \
    --mem-mode student \
    --limit "$limit" \
    --out "$out" \
    --no-student-enable-thinking \
    --no-answer-enable-thinking \
    --no-embedding-fp16 \
    --no-print-io \
    > "${LOG_DIR}/eval_${name}.log" 2>&1
  python "${SCRIPT_DIR}/score_jsonl.py" "$out"
}

for spec in "${splits[@]}"; do
  IFS='|' read -r name data limit <<<"$spec"
  run_one "$name" "$data" "$limit"
done

echo "paper eval finished -> ${OUT_DIR}"
