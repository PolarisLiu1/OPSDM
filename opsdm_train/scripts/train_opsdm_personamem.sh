#!/bin/bash
# ============================================================================
# OPSDM PersonaMem memory training (chunk-level self-distillation + harness)
#
# Default layout (5 GPUs: 0-3 train, 4 replay):
#   online replay (student vLLM on GPU 4, same weights as MODEL_PATH)
#   → student rollout (colocated vLLM on GPUs 0-3)
#   → MemoryHarness via aux vLLM (same no-think model; not Qwen3-14B)
#   → wait aux vLLM exit + VRAM free → FSDP update
# Teacher KL = frozen FSDP ref, then EMA.
#
# Paper student is Qwen3-4B (not Instruct). Thinking is off unless you set
# STUDENT_ENABLE_THINKING / TEACHER_ENABLE_THINKING. The script also drops
# enable_thinking when the chat template has no such switch.
#
# Recommended run (parquet exists, auto replay vLLM — single terminal):
#   export MODEL_PATH=/path/to/Qwen3-4B
#   export AUX_VLLM_ENABLE=true
#   export GPUS_PER_NODE=4 TP_SIZE=4 REPLAY_VLLM_GPU=4 CUDA_VISIBLE_DEVICES=0,1,2,3,4
#   export TRAIN_FILE=/path/to/data/opsdm_personamem_0623/train.parquet
#   bash scripts/train_opsdm_personamem.sh
#
# Optional 14B harness (override):
#   export AUX_VLLM_MODEL_PATH=/path/to/Qwen3-14B AUX_VLLM_TP=4 AUX_VLLM_GPUS=0,1,2,3
#
# First-time data prep (needs teacher vLLM on port 8001):
#   vllm serve /path/to/Qwen3-4B --port 8001 --tensor-parallel-size 1
#   export MODEL_PATH=/path/to/Qwen3-4B OPSDM_DATA_TAG=opsdm_personamem_0623
#   bash scripts/train_opsdm_personamem.sh
#
# Minimal run (parquet already built):
#   export MODEL_PATH=/path/to/Qwen3-4B
#   export TRAIN_FILE=/path/to/train.parquet
#   bash scripts/train_opsdm_personamem.sh
#
# 4×32GB + Qwen3-4B (OOM on Adam step if vLLM stays resident):
#   export TRAIN_BATCH_SIZE=2 PPO_MINI_BATCH_SIZE=2 GPU_MEMORY_UTIL=0.22
#   export MAX_PROMPT_LENGTH=5120 MAX_RESPONSE_LENGTH=512 ROLLOUT_MAX_MODEL_LEN=8192
#   export FREE_CACHE_ENGINE=true   # frees vLLM VRAM for FSDP; if cumem wake_up fails, keep false and lower util
#
# 2×48GB starting point (tune if OOM):
#   export TRAIN_BATCH_SIZE=4 PPO_MINI_BATCH_SIZE=4 PPO_MICRO_BATCH_SIZE_PER_GPU=1
#   export MAX_RESPONSE_LENGTH=1024 GPU_MEMORY_UTIL=0.55 HARNESS_WORKERS=8
#
# vLLM sleep/wake (free_cache_engine=True) can crash cumem on wake_up; default is False.
# If OOM without sleep, try: FREE_CACHE_ENGINE=true GPU_MEMORY_UTIL=0.3 TP_SIZE=1
# ============================================================================
set -x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
TRAIN_ROOT="${REPO_ROOT}/opsdm_train"
SRC_ROOT="${TRAIN_ROOT}/src"

ulimit -n 65535
export PYTHONPATH="${TRAIN_ROOT}:${SRC_ROOT}:${PYTHONPATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
export MASTER_PORT=${MASTER_PORT:-$(shuf -i 29500-39999 -n 1)}

ray stop --force 2>/dev/null || true
# Base OPSDM defaults (EMA on). Override via env when ablating.
export EMA_TEACHER_ENABLE=${EMA_TEACHER_ENABLE:-true}
export IEWD_ENABLE=${IEWD_ENABLE:-false}

MODEL_PATH=${MODEL_PATH:?MODEL_PATH required}
MODEL_NAME=${MODEL_NAME:-$(basename "$MODEL_PATH")}
# Frozen ref for KL; default = student (4B self-distillation). Override for stronger teacher.
TEACHER_MODEL_PATH=${TEACHER_MODEL_PATH:-$MODEL_PATH}
TEACHER_MODEL_NAME=${TEACHER_MODEL_NAME:-$(basename "$TEACHER_MODEL_PATH")}

# Templates without enable_thinking have no think mode.
CHAT_TEMPLATE_HAS_THINKING=false
if [ -f "${MODEL_PATH}/tokenizer_config.json" ] && grep -q "enable_thinking" "${MODEL_PATH}/tokenizer_config.json"; then
  CHAT_TEMPLATE_HAS_THINKING=true
fi
if [ "$CHAT_TEMPLATE_HAS_THINKING" != "true" ]; then
  export OPSDM_PASS_ENABLE_THINKING=0
  # Full recipe stays on, with EMA teacher updates.
  EMA_TEACHER_ENABLE=true
  STUDENT_ENABLE_THINKING=false
  TEACHER_ENABLE_THINKING=false
else
  export OPSDM_PASS_ENABLE_THINKING=${OPSDM_PASS_ENABLE_THINKING:-1}
fi

DATA_DIR=${DATA_DIR:-"${REPO_ROOT}/data"}
MEM_AGENT_DATA=${MEM_AGENT_DATA:-"${REPO_ROOT}/../MemAgent-mine/data"}
CURRICULUM_TRAIN_JSONL=${CURRICULUM_TRAIN_JSONL:-"${MEM_AGENT_DATA}/processed/personamem_curriculum_train.jsonl"}
CURRICULUM_TEST_128K_JSONL=${CURRICULUM_TEST_128K_JSONL:-"${MEM_AGENT_DATA}/processed/personamem_curriculum_test_128k.jsonl"}
QUESTIONS_32K_CSV=${QUESTIONS_32K_CSV:-"${MEM_AGENT_DATA}/questions_32k.csv"}
QUESTIONS_128K_CSV=${QUESTIONS_128K_CSV:-"${MEM_AGENT_DATA}/questions_128k.csv"}
SHARED_CONTEXTS_JSONL=${SHARED_CONTEXTS_JSONL:-"${MEM_AGENT_DATA}/shared_contexts_32k.jsonl"}
SHARED_CONTEXTS_128K_JSONL=${SHARED_CONTEXTS_128K_JSONL:-"${MEM_AGENT_DATA}/shared_contexts_128k.jsonl"}
SAMPLE_128K=${SAMPLE_128K:-50}
SAMPLE_128K_SEED=${SAMPLE_128K_SEED:-42}
LEGACY_ALL_CONTEXTS=${LEGACY_ALL_CONTEXTS:-false}
# Legacy question-split data (overlapping contexts); set PERSONAMEM_JSONL to use instead.
PERSONAMEM_JSONL=${PERSONAMEM_JSONL:-}
# Multi-dataset prep (comma-separated): personamem,prefeval_explicit,prefeval_implicit,perma
OPSDM_DATASETS=${OPSDM_DATASETS:-personamem}
# Default restored to the pre-DPO OPSDM data path.
# Override OPSDM_DATA_TAG or OPSDM_OUT_DIR to create another isolated data version.
OPSDM_DATA_TAG=${OPSDM_DATA_TAG:-opsdm_personamem_0623_32k_plus_30x128k}
OPSDM_OUT_DIR=${OPSDM_OUT_DIR:-"${DATA_DIR}/${OPSDM_DATA_TAG}"}
TRAIN_FILE=${TRAIN_FILE:-"${OPSDM_OUT_DIR}/train.parquet"}
PERMA_TRAIN_USERS=${PERMA_TRAIN_USERS:-user354,user334}
PREFEVAL_TRAIN_SIZE=${PREFEVAL_TRAIN_SIZE:-200}
PREFEVAL_TEST_SIZE=${PREFEVAL_TEST_SIZE:-800}
VAL_FILE=${VAL_FILE:-"${REPO_ROOT}/data/processed/personamem_curriculum_test_32k.jsonl"}
TEST_FREQ=${TEST_FREQ:-0}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-false}
MCQ_VAL_ENABLE=${MCQ_VAL_ENABLE:-false}
MCQ_VAL_BATCH_SIZE=${MCQ_VAL_BATCH_SIZE:-8}
DATA_PREP_TEACHER_BASE_URL=${DATA_PREP_TEACHER_BASE_URL:-http://127.0.0.1:8001/v1}
DATA_PREP_TEACHER_MODEL_PATH=${DATA_PREP_TEACHER_MODEL_PATH:-$TEACHER_MODEL_PATH}

train_batch_size=${TRAIN_BATCH_SIZE:-8}
# Must divide train_batch_size (verl agent_loop chunks prompts evenly across workers)
agent_num_workers=${AGENT_NUM_WORKERS:-$train_batch_size}
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-$train_batch_size}
ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU:-2}
learning_rate=${LEARNING_RATE:-1e-6}
lr_warmup_steps=${LR_WARMUP_STEPS:-10}
lr_scheduler_type=${LR_SCHEDULER_TYPE:-cosine}
lr_min_ratio=${LR_MIN_RATIO:-0.1}
# Empty/unset = no KL response cap (full masked response tokens; independent of MASK_MEMORY_OPERATIONS_ONLY).
max_response_kl_tokens=${MAX_RESPONSE_KL_TOKENS:-1024}
opsdm_max_response_kl_tokens=${max_response_kl_tokens:-null}
total_epochs=${TOTAL_EPOCHS:-1}
max_prompt_length=${MAX_PROMPT_LENGTH:-7500}
max_response_length=${MAX_RESPONSE_LENGTH:-2048}
opd_loss_type=${OPD_LOSS_TYPE:-forward_kl}
opd_max_length=${OPD_MAX_LENGTH:-10000}
kl_clip_tau=${KL_CLIP_TAU:-2.0}
iewd_enable=${IEWD_ENABLE:-false}
iewd_beta=${IEWD_BETA:-0.5}
iewd_gamma=${IEWD_GAMMA:-1.0}
iewd_weight_floor=${IEWD_WEIGHT_FLOOR:-0.05}
iewd_weight_cap=${IEWD_WEIGHT_CAP:-3.0}
iewd_weight_normalize=${IEWD_WEIGHT_NORMALIZE:-true}
aux_vllm_enable=${AUX_VLLM_ENABLE:-true}
aux_vllm_port=${AUX_VLLM_PORT:-8003}
aux_vllm_max_model_len=${AUX_VLLM_MAX_MODEL_LEN:-16384}
# Harness uses the same Qwen3-4B as the student unless AUX_VLLM_MODEL_PATH is set.
aux_vllm_model_path=${AUX_VLLM_MODEL_PATH:-$MODEL_PATH}
aux_vllm_model_name=${AUX_VLLM_MODEL_NAME:-$(basename "$aux_vllm_model_path")}
aux_vllm_gpus=${AUX_VLLM_GPUS:-0}
aux_vllm_tp=${AUX_VLLM_TP:-1}
aux_vllm_gpu_memory_util=${AUX_VLLM_GPU_MEM_UTIL:-0.4}
aux_vllm_gpu_clear_timeout_s=${AUX_VLLM_GPU_CLEAR_TIMEOUT_S:-${AUX_VLLM_GPU_CLEAR_WAIT_S:-1024.0}}
dpo_enable=${DPO_ENABLE:-false}
dpo_beta=${DPO_BETA:-0.1}
dpo_loss_weight=${DPO_LOSS_WEIGHT:-0.1}
dpo_kl_weight=${DPO_KL_WEIGHT:-1.0}
ema_teacher_enable=${EMA_TEACHER_ENABLE:-true}
ema_teacher_alpha=${EMA_TEACHER_ALPHA:-0.999}
# true = KL only on memory_operations tokens; false = full JSON response.
mask_memory_operations_only=${MASK_MEMORY_OPERATIONS_ONLY:-true}
online_student_replay_enable=${ONLINE_STUDENT_REPLAY_ENABLE:-true}
episode_batch_sampler_enable=${EPISODE_BATCH_SAMPLER_ENABLE:-true}
episode_batch_contexts_min=${EPISODE_BATCH_CONTEXTS_MIN:-1}
episode_batch_contexts_max=${EPISODE_BATCH_CONTEXTS_MAX:-8}
episode_batch_contexts_target=${EPISODE_BATCH_CONTEXTS_TARGET:-8}
episode_batch_shuffle_chunks=${EPISODE_BATCH_SHUFFLE_CHUNKS:-true}
online_student_replay_max_prior_chunks=${ONLINE_STUDENT_REPLAY_MAX_PRIOR_CHUNKS:-0}
online_student_replay_max_tokens=${ONLINE_STUDENT_REPLAY_MAX_TOKENS:-2048}
online_student_replay_temperature=${ONLINE_STUDENT_REPLAY_TEMPERATURE:-0.0}
online_student_replay_concurrency=${ONLINE_STUDENT_REPLAY_CONCURRENCY:-4}
replay_embedding_max_length=${REPLAY_EMBEDDING_MAX_LENGTH:-8192}
replay_embedding_batch_size=${REPLAY_EMBEDDING_BATCH_SIZE:-32}
# BGE on a single GPU (required; devices=null spawns slow multi-GPU pool). Default cuda:0.
replay_embedding_gpu=${REPLAY_EMBEDDING_GPU:-5}
export REPLAY_EMBEDDING_GPU=$replay_embedding_gpu
replay_vllm_health_wait_s=${REPLAY_VLLM_HEALTH_WAIT_S:-30}
# Replay vLLM VRAM fraction (default 0.75; 0.85 OOMs if GPU already has ~6 GiB in use).
replay_vllm_gpu_memory_util=${REPLAY_VLLM_GPU_MEM_UTIL:-0.75}
# Optional replay vLLM tuning (trainer auto-starts vLLM by default; no manual deploy).
# Set REPLAY_VLLM_BASE_URL only if you already run an external replay server.
REPLAY_VLLM_BASE_URL=${REPLAY_VLLM_BASE_URL:-}
REPLAY_CHECKPOINT_DIR=${REPLAY_CHECKPOINT_DIR:-}
REPLAY_VLLM_PORT=${REPLAY_VLLM_PORT:-8002}
# Physical GPU index for replay vLLM. Default: GPUS_PER_NODE (e.g. training on 0-3 → replay on 4).
REPLAY_VLLM_GPU=${REPLAY_VLLM_GPU:-4}
REPLAY_VLLM_TP=${REPLAY_VLLM_TP:-1}
AUTO_START_REPLAY_VLLM=${AUTO_START_REPLAY_VLLM:-true}
# Expose training GPUs + replay GPU. Override if your layout differs.
# Example 5-GPU node: train 0-3, replay 4 → CUDA_VISIBLE_DEVICES=0,1,2,3,4
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4}
tp_size=${TP_SIZE:-4}
gpu_memory_util=${GPU_MEMORY_UTIL:-0.32}
rollout_max_model_len=${ROLLOUT_MAX_MODEL_LEN:-10000}
harness_port=${HARNESS_PORT:-8000}
harness_workers=${HARNESS_WORKERS:-4}
embedding_model=${EMBEDDING_MODEL:?EMBEDDING_MODEL required}
chunk_tokens=${CHUNK_TOKENS:-2048}
chunk_soft_overflow=${CHUNK_SOFT_OVERFLOW:-512}
retrieval_top_k=${RETRIEVAL_TOP_K:-10}
per_query_top_k=${PER_QUERY_TOP_K:-2}
similarity_threshold=${SIMILARITY_THRESHOLD:-0.3}
final_memory_top_k=${FINAL_MEMORY_TOP_K:-10}
memory_schema=${MEMORY_SCHEMA:-structured}
retrieval_source=${RETRIEVAL_SOURCE:-online_replay}
print_teacher_decisions=${PRINT_TEACHER_DECISIONS:-true}
print_teacher_decision_max_chars=${PRINT_TEACHER_DECISION_MAX_CHARS:-2000}
rollout_name=${ROLLOUT_NAME:-vllm}
# false = keep vLLM resident (avoids cumem wake_up invalid argument); true saves VRAM for FSDP
free_cache_engine=${FREE_CACHE_ENGINE:-false}
# Qwen3 reasoning switch. Paper recipe keeps both off.
STUDENT_ENABLE_THINKING=${STUDENT_ENABLE_THINKING:-${ENABLE_THINKING:-false}}
TEACHER_ENABLE_THINKING=${TEACHER_ENABLE_THINKING:-false}
if [ "$STUDENT_ENABLE_THINKING" = "True" ] || [ "$STUDENT_ENABLE_THINKING" = "true" ]; then
  rollout_temperature=${ROLLOUT_TEMPERATURE:-1.0}
else
  rollout_temperature=${ROLLOUT_TEMPERATURE:-0.7}
fi

if [ ! -f "$TRAIN_FILE" ]; then
  OUT_DIR="$OPSDM_OUT_DIR"
  PREP_ARGS=(
    --out-dir "$OUT_DIR"
    --embedding-model "$embedding_model"
    --chunk-tokens "$chunk_tokens"
    --chunk-soft-overflow "$chunk_soft_overflow"
    --tokenizer "$MODEL_PATH"
    --retrieval-top-k "$retrieval_top_k"
    --similarity-threshold "$similarity_threshold"
    --memory-schema "$memory_schema"
    --retrieval-source "$retrieval_source"
    --print-teacher-decision-max-chars "$print_teacher_decision_max_chars"
    --teacher-base-url "$DATA_PREP_TEACHER_BASE_URL"
    --teacher-model-path "$DATA_PREP_TEACHER_MODEL_PATH"
  )
  if [ "$print_teacher_decisions" = "true" ] || [ "$print_teacher_decisions" = "True" ]; then
    PREP_ARGS+=(--print-teacher-decisions)
  else
    PREP_ARGS+=(--no-print-teacher-decisions)
  fi
  if [ "$TEACHER_ENABLE_THINKING" = "true" ] || [ "$TEACHER_ENABLE_THINKING" = "True" ]; then
    PREP_ARGS+=(--teacher-enable-thinking)
  fi
  if [ -n "$OPSDM_DATASETS" ]; then
    echo "Building multi-dataset OPSDM parquet: ${OPSDM_DATASETS} -> ${OUT_DIR}"
    python data_prep/prepare_opsdm_personamem.py \
      --datasets "$OPSDM_DATASETS" \
      --perma-train-users "$PERMA_TRAIN_USERS" \
      --prefeval-train-size "$PREFEVAL_TRAIN_SIZE" \
      --prefeval-test-size "$PREFEVAL_TEST_SIZE" \
      --curriculum-train-jsonl "$CURRICULUM_TRAIN_JSONL" \
      --curriculum-test-128k-jsonl "$CURRICULUM_TEST_128K_JSONL" \
      --questions-32k-csv "$QUESTIONS_32K_CSV" \
      --questions-128k-csv "$QUESTIONS_128K_CSV" \
      --contexts-jsonl "$SHARED_CONTEXTS_JSONL" \
      --contexts-128k-jsonl "$SHARED_CONTEXTS_128K_JSONL" \
      --sample-128k "$SAMPLE_128K" \
      --sample-128k-seed "$SAMPLE_128K_SEED" \
      "${PREP_ARGS[@]}"
    TRAIN_FILE="${OUT_DIR}/train.parquet"
  elif [ -n "$PERSONAMEM_JSONL" ]; then
    echo "Building OPSDM parquet from legacy question-split JSONL: ${PERSONAMEM_JSONL}"
    python -m data_prep.prepare_opsdm_personamem \
      --train-json "$PERSONAMEM_JSONL" \
      "${PREP_ARGS[@]}"
    TRAIN_FILE="${OUT_DIR}/train.parquet"
  else
    PREP_CONTEXT_ARGS=(
      --curriculum-train-jsonl "$CURRICULUM_TRAIN_JSONL"
      --curriculum-test-128k-jsonl "$CURRICULUM_TEST_128K_JSONL"
      --questions-32k-csv "$QUESTIONS_32K_CSV"
      --questions-128k-csv "$QUESTIONS_128K_CSV"
      --contexts-jsonl "$SHARED_CONTEXTS_JSONL"
      --contexts-128k-jsonl "$SHARED_CONTEXTS_128K_JSONL"
      --sample-128k "$SAMPLE_128K"
      --sample-128k-seed "$SAMPLE_128K_SEED"
    )
    if [ "$LEGACY_ALL_CONTEXTS" = "true" ] || [ "$LEGACY_ALL_CONTEXTS" = "True" ]; then
      echo "Building OPSDM parquet (legacy): all 32k + sample ${SAMPLE_128K} from 128k"
      PREP_CONTEXT_ARGS+=(--legacy-all-contexts)
    else
      echo "Building OPSDM parquet: curriculum train (${CURRICULUM_TRAIN_JSONL}) + sample ${SAMPLE_128K} 128k (exclude test_128k)"
    fi
    python data_prep/prepare_opsdm_personamem.py \
      "${PREP_CONTEXT_ARGS[@]}" \
      "${PREP_ARGS[@]}"
    TRAIN_FILE="${OUT_DIR}/train.parquet"
  fi
fi

if [ "$CHAT_TEMPLATE_HAS_THINKING" != "true" ]; then
  THINK_TAG=instruct
elif [ "$STUDENT_ENABLE_THINKING" = "True" ] || [ "$STUDENT_ENABLE_THINKING" = "true" ]; then
  THINK_TAG=sthink-tthink
elif [ "$TEACHER_ENABLE_THINKING" = "True" ] || [ "$TEACHER_ENABLE_THINKING" = "true" ]; then
  THINK_TAG=snothink-tthink
else
  THINK_TAG=snothink-tnothink
fi
EXP_VERSION=${EXP_VERSION:-base}
EXP_NAME=${EXP_NAME:-${MODEL_NAME}-OPSDM-t${TEACHER_MODEL_NAME}-${opd_loss_type}-${THINK_TAG}-c${chunk_tokens}-lr${learning_rate}-${EXP_VERSION}}
OUTPUT_ROOT=${OUTPUT_ROOT:-"${REPO_ROOT}/outputs"}
output_dir="${OUTPUT_ROOT}/${EXP_NAME}"
mkdir -p "$output_dir"

# SwanLab experiment tracking (verl Tracking backend; see MemAgent run_personamem_ppo.sh)
export SWANLAB_LOG_DIR=${SWANLAB_LOG_DIR:-${output_dir}/swanlab}
export SWANLAB_MODE=${SWANLAB_MODE:-cloud}
# Cloud upload requires API key in env, e.g. export SWANLAB_API_KEY=...
TRAINER_LOGGER=${TRAINER_LOGGER:-'[console,swanlab]'}

GPUS_PER_NODE=${GPUS_PER_NODE:-4}
# Default replay GPU = first index after training pool (GPUS_PER_NODE → physical GPU 4 when train uses 0-3).
if [ -z "$REPLAY_VLLM_GPU" ] && [ "$online_student_replay_enable" = "true" ] && [ "$AUTO_START_REPLAY_VLLM" = "true" ]; then
  REPLAY_VLLM_GPU=$GPUS_PER_NODE
fi

echo "=== OPSDM Training ==="
echo "MODEL_PATH:         $MODEL_PATH"
echo "TEACHER_MODEL_PATH: $TEACHER_MODEL_PATH"
echo "TRAIN_FILE:         $TRAIN_FILE"
echo "OPSDM_DATASETS:     ${OPSDM_DATASETS:-<curriculum default>}"
echo "CHUNK_TOKENS:       $chunk_tokens"
echo "memory_schema:      $memory_schema"
echo "retrieval_source:   $retrieval_source"
echo "retrieval:          chunk per_query_top_k=$per_query_top_k merged_top_k=$retrieval_top_k threshold=$similarity_threshold | final_mcq top_k=$final_memory_top_k threshold=$similarity_threshold"
echo "print_decisions:    $print_teacher_decisions  max_chars: $print_teacher_decision_max_chars"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "GPUS_PER_NODE:      $GPUS_PER_NODE  TP_SIZE: $tp_size"
echo "train_batch_size:   $train_batch_size  agent_workers: $agent_num_workers  lr: $learning_rate  warmup: $lr_warmup_steps  sched: $lr_scheduler_type  min_lr_ratio: $lr_min_ratio  kl_tokens_cap: ${max_response_kl_tokens:-disabled}"
echo "enable_thinking:    template=$CHAT_TEMPLATE_HAS_THINKING student=$STUDENT_ENABLE_THINKING teacher=$TEACHER_ENABLE_THINKING  rollout_temp: $rollout_temperature"
echo "dpo_enable:         $dpo_enable  dpo_beta: $dpo_beta  dpo_loss_weight: $dpo_loss_weight  dpo_kl_weight: $dpo_kl_weight"
echo "iewd:               $iewd_enable  beta: $iewd_beta  gamma: $iewd_gamma  floor: $iewd_weight_floor  cap: $iewd_weight_cap  normalize: $iewd_weight_normalize"
echo "aux_vllm:           $aux_vllm_enable  model: $aux_vllm_model_path  gpus: $aux_vllm_gpus tp: $aux_vllm_tp  util: $aux_vllm_gpu_memory_util  port: $aux_vllm_port  clear_timeout: ${aux_vllm_gpu_clear_timeout_s}s"
if [ "$aux_vllm_enable" = "true" ] || [ "$aux_vllm_enable" = "True" ]; then
  echo "aux_workflow:       replay(GPU${REPLAY_VLLM_GPU:-?}, ${MODEL_NAME}) → rollout(0-$((GPUS_PER_NODE - 1))) → harness-${aux_vllm_model_name}(${aux_vllm_gpus}) → wait exit → FSDP"
fi
echo "ema_teacher:        $ema_teacher_enable  alpha: $ema_teacher_alpha  mask_memory_ops_only: $mask_memory_operations_only"
echo "mcq_val:            $MCQ_VAL_ENABLE  file: $VAL_FILE  test_freq: $TEST_FREQ  batch_size: $MCQ_VAL_BATCH_SIZE"
echo "online_replay:      $online_student_replay_enable  max_prior: $online_student_replay_max_prior_chunks  max_tokens: $online_student_replay_max_tokens"
echo "replay_embed:       max_len=$replay_embedding_max_length batch=$replay_embedding_batch_size gpu=$replay_embedding_gpu"
if [ -n "$REPLAY_VLLM_BASE_URL" ]; then
  replay_ckpt_dir="${REPLAY_CHECKPOINT_DIR:-${output_dir}/replay_ckpt}"
  echo "replay_vllm:        external $REPLAY_VLLM_BASE_URL  checkpoint_dir: $replay_ckpt_dir"
elif [ "$online_student_replay_enable" = "true" ] && [ "$AUTO_START_REPLAY_VLLM" = "true" ]; then
  replay_ckpt_dir="${REPLAY_CHECKPOINT_DIR:-${output_dir}/replay_ckpt}"
  echo "replay_vllm:        auto-start port $REPLAY_VLLM_PORT  gpu: $REPLAY_VLLM_GPU  checkpoint_dir: $replay_ckpt_dir"
  echo "replay_vllm_env:    VLLM_USE_V1=1 VLLM_USE_FLASHINFER_SAMPLER=0 (no TORCH_SDPA; colocated rollout keeps TORCH_SDPA)"
else
  replay_ckpt_dir=""
  echo "replay_vllm:        <colocated actor rollout vLLM>"
fi
echo "episode_batch:      $episode_batch_sampler_enable (contexts ${episode_batch_contexts_min}-${episode_batch_contexts_max}, target ${episode_batch_contexts_target}, shuffle_chunks ${episode_batch_shuffle_chunks})"
echo "output_dir:         $output_dir"
echo "swanlab_log_dir:    $SWANLAB_LOG_DIR  mode: $SWANLAB_MODE  logger: $TRAINER_LOGGER"
if [ "$SWANLAB_MODE" = "cloud" ] && [ -z "${SWANLAB_API_KEY:-}" ]; then
  echo "WARN: SWANLAB_MODE=cloud but SWANLAB_API_KEY is unset; SwanLab may fail to upload."
fi
if [ $((train_batch_size % agent_num_workers)) -ne 0 ]; then
  echo "ERROR: TRAIN_BATCH_SIZE ($train_batch_size) must be divisible by AGENT_NUM_WORKERS ($agent_num_workers)"
  exit 1
fi
echo "========================"

REPLAY_HYDRA_OVERRIDES=()
if [ -n "$REPLAY_VLLM_BASE_URL" ]; then
  replay_ckpt_dir="${REPLAY_CHECKPOINT_DIR:-${output_dir}/replay_ckpt}"
  mkdir -p "$replay_ckpt_dir"
  REPLAY_HYDRA_OVERRIDES=(
    "opsdm.online_student_replay.external_vllm_base_url=$REPLAY_VLLM_BASE_URL"
    "opsdm.online_student_replay.replay_checkpoint_dir=$replay_ckpt_dir"
    "opsdm.online_student_replay.export_replay_checkpoint=true"
    "opsdm.online_student_replay.auto_start_replay_vllm=false"
  )
elif [ "$online_student_replay_enable" = "true" ] && [ "$AUTO_START_REPLAY_VLLM" = "true" ]; then
  replay_ckpt_dir="${REPLAY_CHECKPOINT_DIR:-${output_dir}/replay_ckpt}"
  mkdir -p "$replay_ckpt_dir"
  REPLAY_HYDRA_OVERRIDES=(
    "opsdm.online_student_replay.auto_start_replay_vllm=true"
    "opsdm.online_student_replay.export_replay_checkpoint=true"
    "opsdm.online_student_replay.replay_checkpoint_dir=$replay_ckpt_dir"
    "opsdm.online_student_replay.replay_vllm_port=$REPLAY_VLLM_PORT"
    "opsdm.online_student_replay.replay_vllm_tp=$REPLAY_VLLM_TP"
    "opsdm.online_student_replay.concurrency=$online_student_replay_concurrency"
    "opsdm.online_student_replay.replay_vllm_health_wait_s=$replay_vllm_health_wait_s"
    "opsdm.online_student_replay.replay_vllm_gpu_memory_utilization=$replay_vllm_gpu_memory_util"
  )
  if [ -n "$REPLAY_VLLM_GPU" ]; then
    REPLAY_HYDRA_OVERRIDES+=("opsdm.online_student_replay.replay_vllm_gpu=$REPLAY_VLLM_GPU")
  fi
elif [ "$online_student_replay_enable" = "true" ]; then
  REPLAY_HYDRA_OVERRIDES=(
    "opsdm.online_student_replay.auto_start_replay_vllm=false"
    "opsdm.online_student_replay.export_replay_checkpoint=false"
  )
fi

AUX_VLLM_HYDRA_OVERRIDES=(
  "opsdm.auxiliary_vllm.enable=$aux_vllm_enable"
  "opsdm.auxiliary_vllm.model_path=$aux_vllm_model_path"
  "opsdm.auxiliary_vllm.model_name=$aux_vllm_model_name"
  "opsdm.auxiliary_vllm.port=$aux_vllm_port"
  "opsdm.auxiliary_vllm.cuda_visible_devices='${aux_vllm_gpus}'"
  "opsdm.auxiliary_vllm.tensor_parallel_size=$aux_vllm_tp"
  "opsdm.auxiliary_vllm.max_model_len=$aux_vllm_max_model_len"
  "opsdm.auxiliary_vllm.gpu_memory_utilization=$aux_vllm_gpu_memory_util"
  "opsdm.auxiliary_vllm.gpu_clear_timeout_s=$aux_vllm_gpu_clear_timeout_s"
)
THINKING_HYDRA_OVERRIDES=()
if [ "$CHAT_TEMPLATE_HAS_THINKING" = "true" ]; then
  THINKING_HYDRA_OVERRIDES=(
    "data.apply_chat_template_kwargs.enable_thinking=${STUDENT_ENABLE_THINKING}"
    "opsdm.teacher_enable_thinking=${TEACHER_ENABLE_THINKING}"
    "opsdm.pass_enable_thinking=true"
  )
else
  # Delete the yaml default so HF/vLLM never receive enable_thinking.
  THINKING_HYDRA_OVERRIDES=(
    "~data.apply_chat_template_kwargs.enable_thinking"
    "opsdm.teacher_enable_thinking=false"
    "opsdm.pass_enable_thinking=false"
  )
fi

python -m opsdm.main_opsdm \
  --config-path "${SRC_ROOT}/opsdm/config" \
  --config-name opsdm_trainer \
  data.train_files="$TRAIN_FILE" \
  data.val_files=null \
  data.return_raw_chat=True \
  "${THINKING_HYDRA_OVERRIDES[@]}" \
  data.train_batch_size=$train_batch_size \
  actor_rollout_ref.rollout.agent.num_workers=$agent_num_workers \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  actor_rollout_ref.rollout.temperature=$rollout_temperature \
  data.max_prompt_length=$max_prompt_length \
  data.max_response_length=$max_response_length \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  +actor_rollout_ref.ref.model.path="$TEACHER_MODEL_PATH" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.actor.optim.lr_warmup_steps=$lr_warmup_steps \
  actor_rollout_ref.actor.optim.lr_scheduler_type=$lr_scheduler_type \
  actor_rollout_ref.actor.optim.min_lr_ratio=$lr_min_ratio \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  data.shuffle=True \
  actor_rollout_ref.actor.optim.lr=$learning_rate \
  actor_rollout_ref.actor.grad_clip=0.1 \
  actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.rollout.name=$rollout_name \
  actor_rollout_ref.rollout.tensor_model_parallel_size=$tp_size \
  actor_rollout_ref.rollout.gpu_memory_utilization=$gpu_memory_util \
  actor_rollout_ref.rollout.max_model_len=$rollout_max_model_len \
  actor_rollout_ref.rollout.free_cache_engine=$free_cache_engine \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=4096 \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=4096 \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=4096 \
  data.filter_overlong_prompts=True \
  data.truncation=left \
  opsdm.loss_type=$opd_loss_type \
  opsd.loss_type=$opd_loss_type \
  opsdm.max_response_kl_tokens=$opsdm_max_response_kl_tokens \
  opsdm.max_length=$opd_max_length \
  opsdm.kl_clip_tau=$kl_clip_tau \
  opsd.kl_clip_tau=$kl_clip_tau \
  opsdm.iewd.enable=$iewd_enable \
  opsdm.iewd.beta=$iewd_beta \
  opsdm.iewd.gamma=$iewd_gamma \
  opsdm.iewd.weight_floor=$iewd_weight_floor \
  opsdm.iewd.weight_cap=$iewd_weight_cap \
  opsdm.iewd.weight_normalize=$iewd_weight_normalize \
  opsdm.dpo.enable=$dpo_enable \
  opsdm.dpo.beta=$dpo_beta \
  opsdm.dpo.loss_weight=$dpo_loss_weight \
  opsdm.dpo.kl_weight=$dpo_kl_weight \
  opsdm.mask_memory_operations_only=$mask_memory_operations_only \
  opsdm.ema_teacher.enable=$ema_teacher_enable \
  opsdm.ema_teacher.alpha=$ema_teacher_alpha \
  opsdm.mcq_val.enable=$MCQ_VAL_ENABLE \
  opsdm.mcq_val.data_path="$VAL_FILE" \
  opsdm.mcq_val.batch_size=$MCQ_VAL_BATCH_SIZE \
  opsdm.mcq_val.memory_schema=$memory_schema \
  opsdm.mcq_val.chunk_soft_overflow=$chunk_soft_overflow \
  opsdm.online_student_replay.enable=$online_student_replay_enable \
  opsdm.online_student_replay.max_prior_chunks=$online_student_replay_max_prior_chunks \
  opsdm.online_student_replay.max_tokens=$online_student_replay_max_tokens \
  opsdm.online_student_replay.temperature=$online_student_replay_temperature \
  opsdm.online_student_replay.concurrency=$online_student_replay_concurrency \
  opsdm.online_student_replay.replay_vllm_health_wait_s=$replay_vllm_health_wait_s \
  opsdm.online_student_replay.embedding_max_length=$replay_embedding_max_length \
  opsdm.online_student_replay.embedding_batch_size=$replay_embedding_batch_size \
  opsdm.online_student_replay.embedding_gpu_id=$replay_embedding_gpu \
  data.episode_batch_sampler.enable=$episode_batch_sampler_enable \
  data.episode_batch_sampler.contexts_per_batch_min=$episode_batch_contexts_min \
  data.episode_batch_sampler.contexts_per_batch_max=$episode_batch_contexts_max \
  data.episode_batch_sampler.contexts_per_batch_target=$episode_batch_contexts_target \
  data.episode_batch_sampler.shuffle_chunks_within_context=$episode_batch_shuffle_chunks \
  data.episode_batch_sampler.shuffle_batches=true \
  data.episode_batch_sampler.drop_last=false \
  opsd.iewd.enable=$iewd_enable \
  opsd.iewd.beta=$iewd_beta \
  opsd.iewd.gamma=$iewd_gamma \
  opsd.iewd.weight_floor=$iewd_weight_floor \
  opsd.iewd.weight_cap=$iewd_weight_cap \
  opsd.iewd.weight_normalize=$iewd_weight_normalize \
  harness.port=$harness_port \
  harness.model_name=$MODEL_NAME \
  harness.model_path=$MODEL_PATH \
  harness.workers=$harness_workers \
  harness.opsdm.embedding_model="$embedding_model" \
  harness.opsdm.chunk_tokens=$chunk_tokens \
  harness.opsdm.retrieval_top_k=$retrieval_top_k \
  harness.opsdm.per_query_top_k=$per_query_top_k \
  harness.opsdm.similarity_threshold=$similarity_threshold \
  harness.opsdm.final_memory_top_k=$final_memory_top_k \
  custom_reward_function.path="${SRC_ROOT}/rewards/opsdm_reward.py" \
  custom_reward_function.name=compute_score \
  reward_model.enable=false \
  reward_model.use_reward_loop=false \
  trainer.experiment_name=$EXP_NAME \
  trainer.project_name=${SWANLAB_PROJECT_NAME:-opsdm} \
  trainer.logger="$TRAINER_LOGGER" \
  trainer.default_local_dir=$output_dir \
  trainer.n_gpus_per_node=$GPUS_PER_NODE \
  trainer.save_freq=10 \
  trainer.test_freq=$TEST_FREQ \
  trainer.val_before_train=$VAL_BEFORE_TRAIN \
  trainer.total_epochs=$total_epochs \
  "${REPLAY_HYDRA_OVERRIDES[@]}" \
  "${AUX_VLLM_HYDRA_OVERRIDES[@]}"
