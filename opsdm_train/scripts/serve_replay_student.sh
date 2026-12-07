#!/bin/bash
# Start a standalone replay vLLM (OPTIONAL — trainer auto-starts replay vLLM by default).
#
# Use this only when debugging replay in isolation, or when AUTO_START_REPLAY_VLLM=false.
#   export MODEL_PATH=/path/to/Qwen3-4B
#   export REPLAY_CHECKPOINT_DIR=/path/to/outputs/.../replay_ckpt
#   # optional: trainer writes HF weights here; first run can seed from base model:
#   [ -d "$REPLAY_CHECKPOINT_DIR" ] || cp -a "$MODEL_PATH" "$REPLAY_CHECKPOINT_DIR"
#   bash scripts/serve_replay_student.sh
#
# Pair with training:
#   export REPLAY_VLLM_BASE_URL=http://127.0.0.1:8002/v1
#   bash scripts/train_opsdm_personamem.sh
#
# vLLM does not hot-reload full weights; use scripts/watch_replay_vllm.sh to restart
# when the trainer overwrites REPLAY_CHECKPOINT_DIR each step.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL_PATH=${MODEL_PATH:?MODEL_PATH required}
REPLAY_CHECKPOINT_DIR=${REPLAY_CHECKPOINT_DIR:-"${REPLAY_CKPT_DIR:-}"}
if [ -z "$REPLAY_CHECKPOINT_DIR" ]; then
  echo "ERROR: set REPLAY_CHECKPOINT_DIR (HF checkpoint dir written by trainer export)"
  exit 1
fi

PORT=${REPLAY_VLLM_PORT:-8002}
TP=${REPLAY_VLLM_TP:-1}
GPU=${REPLAY_VLLM_GPU:-0}
MAX_MODEL_LEN=${REPLAY_MAX_MODEL_LEN:-10000}
GPU_MEM_UTIL=${REPLAY_GPU_MEMORY_UTIL:-0.85}

if [ ! -d "$REPLAY_CHECKPOINT_DIR" ]; then
  echo "Replay checkpoint dir missing; seeding from MODEL_PATH: $MODEL_PATH"
  mkdir -p "$(dirname "$REPLAY_CHECKPOINT_DIR")"
  cp -a "$MODEL_PATH" "$REPLAY_CHECKPOINT_DIR"
fi

export CUDA_VISIBLE_DEVICES=$GPU
# Replay vLLM uses V1 default attention; TORCH_SDPA forces a broken V0 fallback.
unset VLLM_ATTENTION_BACKEND
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
export VLLM_USE_V1=${VLLM_USE_V1:-1}

echo "Serving replay student from: $REPLAY_CHECKPOINT_DIR"
echo "Port: $PORT  TP: $TP  GPU: $GPU  max_model_len: $MAX_MODEL_LEN"

exec vllm serve "$REPLAY_CHECKPOINT_DIR" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --tensor-parallel-size "$TP" \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --enforce-eager
