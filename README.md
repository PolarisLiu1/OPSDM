# OPSDM

**On-Policy Self-Distillation for Personalized Agent Memory via Dual-Perspective Supervision**

Personalized agents have to write, update, and retrieve user-specific facts over dialogues that are much longer than one context window. Sequence-level RL only scores the memory bank after the whole dialogue, so every chunk receives the same delayed reward. **OPSDM** instead supervises each chunk at the **token** level.

## Method

<p align="center">
  <img src="fig/opsdm.png" alt="OPSDM overview: online replay, dual-perspective privileged information, and token-level self-distillation" width="100%">
</p>
<p align="center"><em>Overview of OPSDM. Before each chunk, online replay rebuilds the memory bank with the current student. The student then writes CREATE or UPDATE operations. Dual-perspective checks (forward consistency and backward utility) plus one closed-loop revision produce a privileged teacher context. A frozen teacher supervises the revised draft token by token. At inference only the student is used.</em></p>

The paper recipe is:

1. **Online replay.** Before writing chunk `c_j`, the current student rebuilds the prefix bank from earlier chunks, so retrieval matches evaluation.
2. **Chunk-level writes.** The student sees the retrieved memories and `c_j`, and emits JSON `memory_operations` (`CREATE` / `UPDATE`).
3. **Dual-perspective supervision.** MemoryHarness runs *forward consistency* (create vs update) and *backward utility* (will this fact answer later questions), then proposes **one** revision of the draft.
4. **Token-level self-distillation.** A frozen (then EMA) teacher scores the same on-policy tokens under that privileged prefix. There is no MCQ reward on memory steps.

At inference the harness and teacher are off. The memory writer is **Qwen3-4B** (not Instruct). The student fills the bank chunk by chunk; a frozen Qwen2.5-7B-Instruct answer model reads retrieved memories and answers the MCQ. Chunk tokenization uses the untrained Qwen3-4B tokenizer.

### Case: what the two checks change

<p align="center">
  <img src="fig/case.png" alt="OPSDM case: forward consistency and backward utility revise a CREATE into an UPDATE" width="100%">
</p>
<p align="center"><em>A user switches from keto to vegan. The student drafts a new CREATE. Forward consistency finds the stored keto entry; backward utility asks whether a future “vegan meal plan” query would still be answerable. Closed-loop verification therefore rewrites the draft as an UPDATE of the existing entry.</em></p>

## Results

Evaluation is greedy (temperature 0). Chunk size is 2048 with a 512-token soft overflow. Retrieval uses top-k 10, per-query top-k 2, and final-answer top-k 10. The memory schema is structured. All six splits use similarity threshold **0.3**.

PersonaMem 128K is the first 150 rows of the curriculum. Average is `0.5 * mean(PersonaMem) + 0.5 * mean(PERMA)`. A row counts as correct only when the JSONL field `correct` is `true`.

| Split | File | Questions | Acc. |
|---|---|---:|---:|
| PersonaMem 32K | `personamem_curriculum_test_32k.jsonl` | 225 | 49.33 |
| PersonaMem 128K | `personamem_curriculum_test_128k.jsonl` | 150 | 48.67 |
| PERMA clean | `perma_user6_4_test_c.jsonl` | 162 | 51.23 |
| PERMA noisy | `perma_user6_4_test_n.jsonl` | 162 | 38.60 |
| PERMA multi-clean | `perma_user6_4_test_multi_c.jsonl` | 57 | 49.38 |
| PERMA multi-noisy | `perma_user6_4_test_multi_n.jsonl` | 57 | 35.09 |
| **Average** | | | **46.29** |

## Installation

Python 3.10+, CUDA GPUs, and a local [verl](https://github.com/volcengine/verl) 0.7 install are required.

```bash
pip install -r requirements.txt
pip install -e /path/to/verl-0.7.0
```

```bash
cd opsdm_train
export PYTHONPATH="$(pwd):$(pwd)/src:${PYTHONPATH:-}"
```

## Training

A typical 5-GPU layout uses GPUs 0–3 for FSDP training and GPU 4 for online-replay vLLM. If `TRAIN_FILE` is missing, `scripts/train_opsdm_personamem.sh` builds parquet first. That step needs a teacher vLLM on port 8001 and the original PersonaMem shared-context files (`MEM_AGENT_DATA`).

```bash
cd opsdm_train
export MODEL_PATH=/path/to/Qwen3-4B
export EMBEDDING_MODEL=/path/to/bge-m3
export TRAIN_FILE=/path/to/train.parquet
export AUX_VLLM_ENABLE=true
export GPUS_PER_NODE=4 TP_SIZE=4 REPLAY_VLLM_GPU=4
export CUDA_VISIBLE_DEVICES=0,1,2,3,4
bash scripts/train_opsdm_personamem.sh
```

This launches `python -m opsdm.main_opsdm` with Hydra config `opsdm_train/src/opsdm/config/opsdm_trainer.yaml`. Defaults match the paper: online replay on, structured schema, similarity 0.3, forward KL with clip tau 2.0, EMA teacher on.

To serve replay vLLM yourself instead of letting the trainer start it:

```bash
export REPLAY_CHECKPOINT_DIR=/path/to/replay_ckpt
bash scripts/serve_replay_student.sh
export REPLAY_VLLM_BASE_URL=http://127.0.0.1:8002/v1
bash scripts/train_opsdm_personamem.sh
```

## Evaluation

The paper eval entry point is `opsdm_train/scripts/paper_eval.sh`. Provide the Qwen3-4B writer checkpoint, Qwen2.5-7B-Instruct, BGE-M3, and the untrained Qwen3-4B tokenizer. By default the writer uses GPU 0, the answer model uses GPU 1, and the embedder uses GPU 2.

```bash
cd opsdm_train
export WRITER_MODEL=/path/to/opsdm-writer
export ANSWER_MODEL=/path/to/Qwen2.5-7B-Instruct
export TOKENIZER=/path/to/Qwen3-4B
export EMBEDDING_MODEL=/path/to/bge-m3
export RUN_NAME=opsdm_full_perma
bash scripts/paper_eval.sh
```

Results go to `eval_outputs/paper/`. The script refuses to overwrite an existing JSONL of the same name. Each split prints `correct/total`. To score a finished file:

```bash
python scripts/score_jsonl.py ../eval_outputs/paper/opsdm_full_perma_personamem_128k.jsonl
```

If the servers are already running, set `START_SERVERS=0`. The writer served name must be `opsdm` and the answer served name must be `answer`, on `WRITER_PORT` (8199) and `ANSWER_PORT` (8499).

For the untrained-writer baseline, set `WRITER_MODEL` to the same Qwen3-4B used as `TOKENIZER`.

## Layout

```
fig/                                 method figure and case figure
data/processed/                      six evaluation JSONL files
opsdm_train/eval/                    PersonaMem / PERMA evaluation
opsdm_train/data_prep/               parquet prep, chunking, MemoryBank, BGE
opsdm_train/harnesses/memory/        CREATE/UPDATE prompts and MemoryHarness
opsdm_train/src/opsdm/               trainer, replay, Hydra config
opsdm_train/src/rewards/opsdm_reward.py
opsdm_train/scripts/train_opsdm_personamem.sh
opsdm_train/scripts/paper_eval.sh
```

## Citation

```bibtex
@article{opsdm2026,
  title={OPSDM: On-Policy Self-Distillation for Personalized Agent Memory via Dual-Perspective Supervision},
  year={2026}
}
```

## License

Use of this code is subject to the licenses of verl, vLLM, the model weights, and any third-party packages you install.
