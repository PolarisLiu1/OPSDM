"""
OPSDM trainer: On-Policy Self-Distillation for Personalized Agent Memory.

Training loop: online replay → student rollout → MemoryHarness → token-level KL.
  Student and teacher share retrieved_context + chunk; the teacher also sees
  <teacher_harness>. There is no MCQ reward on memory steps.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

from verl.protocol import DataProto
from verl.trainer.ppo.ray_trainer import compute_response_mask
from verl.utils.metric import reduce_metrics

from harnesses.memory import MemoryHarness
from harnesses._api import strip_think, vllm_extra_body
from harnesses.memory.prompts import format_student_user_prompt
from data_prep.opsdm_context import EMPTY_RETRIEVED_CONTEXT
from data_prep.opsdm_memory import MemoryBank
from data_prep.opsdm_replay_shared import (
    build_chunk_embedding_cache,
    chunk_texts_for_episode_items,
    load_stored_chunk_embedding,
    retrieve_bank_with_query_emb,
    retrieve_bank_with_user_queries,
)
from opsdm.batch_builder_opsdm import build_opsdm_batch_from_verl_batch
from opsdm.trainer_base import OPSDMTrainerBase, _task_cfg, py_logger
from opsdm.replay_vllm_server import ReplayVLLMServerManager

logger = logging.getLogger(__name__)


@dataclass
class _EpisodeReplayState:
    """Incremental replay state: bank reflects the first ``prepared_count`` prior chunks."""

    prepared_count: int
    bank: MemoryBank
    memory_schema: str
    chunk_emb_cache: dict[str, np.ndarray]


@dataclass
class _ReplayChunkResult:
    retrieved_context: str
    n_replayed: int
    retrieved_indices: list[int]
    retrieved_scores: list[float]
    bank_size: int


def chat_template_supports_enable_thinking(tokenizer) -> bool:
    """True when the HF chat template actually branches on ``enable_thinking``."""
    template = getattr(tokenizer, "chat_template", None) or ""
    return "enable_thinking" in template


def drop_enable_thinking_if_unsupported(config, tokenizer) -> bool:
    """Strip thinking kwargs when the tokenizer has no think mode.

    Templates without an ``enable_thinking`` branch reject that chat-template kwarg.
    Call this before the RL dataset is tokenized. Returns True when thinking
    kwargs are still valid.
    """
    if chat_template_supports_enable_thinking(tokenizer):
        return True

    os.environ["OPSDM_PASS_ENABLE_THINKING"] = "0"
    from omegaconf import OmegaConf, open_dict

    chat_kwargs = config.data.get("apply_chat_template_kwargs", None)
    if OmegaConf.is_config(chat_kwargs):
        with open_dict(chat_kwargs):
            chat_kwargs.pop("enable_thinking", None)
    elif isinstance(chat_kwargs, dict):
        chat_kwargs.pop("enable_thinking", None)

    opsdm_cfg = config.get("opsdm", None)
    if OmegaConf.is_config(opsdm_cfg):
        with open_dict(opsdm_cfg):
            opsdm_cfg.teacher_enable_thinking = False
            opsdm_cfg.pass_enable_thinking = False
    py_logger.info(
        "Chat template has no enable_thinking; teacher/student thinking flags are disabled",
    )
    return False


class OPSDMTrainer(OPSDMTrainerBase):
    """PersonaMem memory OPSDM; reuses OPSDM worker + divergences."""

    def __init__(self, *args, **kwargs):
        config = kwargs.get("config") or args[0]
        saved_benchmark = config.get("benchmark", "opsdm")
        if saved_benchmark != "math":
            config.benchmark = "math"
        super().__init__(*args, **kwargs)
        self.benchmark = "opsdm"
        self.memory_bank = None
        self._bank_added_indices = set()
        self.train_data_items = []
        self.train_embeddings = None
        self.val_data_items = []
        self.val_embeddings = None

        from rewards.opsdm_reward import compute_score
        self.reward_fn = compute_score

        opsdm_cfg = config.get("opsdm", {})
        self.pass_enable_thinking = (
            os.environ.get("OPSDM_PASS_ENABLE_THINKING", "1").strip().lower()
            not in ("0", "false", "no")
        ) and bool(opsdm_cfg.get("pass_enable_thinking", True))
        self.teacher_enable_thinking = (
            bool(opsdm_cfg.get("teacher_enable_thinking", True)) and self.pass_enable_thinking
        )
        self.teacher_apply_chat_template_kwargs = dict(self.apply_chat_template_kwargs)
        if self.pass_enable_thinking:
            self.teacher_apply_chat_template_kwargs["enable_thinking"] = self.teacher_enable_thinking
        else:
            self.apply_chat_template_kwargs.pop("enable_thinking", None)
            self.teacher_apply_chat_template_kwargs.pop("enable_thinking", None)
        self.mask_memory_operations_only = bool(
            opsdm_cfg.get("mask_memory_operations_only", False)
        )
        self.log_train_sample = bool(opsdm_cfg.get("log_train_sample", True))
        self.log_train_sample_max_chars = int(opsdm_cfg.get("log_train_sample_max_chars", 5000))
        replay_cfg = opsdm_cfg.get("online_student_replay", {})
        self.online_student_replay_enable = bool(replay_cfg.get("enable", False))
        self.online_student_replay_max_prior_chunks = int(replay_cfg.get("max_prior_chunks", 0) or 0)
        self.online_student_replay_max_tokens = int(replay_cfg.get("max_tokens", 1024))
        self.online_student_replay_temperature = float(replay_cfg.get("temperature", 0.0))
        self.online_student_replay_group_by_episode = bool(
            replay_cfg.get("group_by_episode", True),
        )
        self.online_student_replay_concurrency = max(
            1, int(replay_cfg.get("concurrency", 4)),
        )
        self._replay_health_wait_s = float(replay_cfg.get("replay_vllm_health_wait_s", 30))
        self._replay_embed_lock = threading.Lock()
        self._replay_embedding_device = self._resolve_replay_embedding_device(replay_cfg)
        self._replay_embedding_max_length = int(
            replay_cfg.get("embedding_max_length", 8192),
        )
        self._replay_embedding_batch_size = max(
            1, int(replay_cfg.get("embedding_batch_size", 32)),
        )
        self._replay_external_base_url = (replay_cfg.get("external_vllm_base_url") or "").strip() or None
        self._replay_checkpoint_dir = (replay_cfg.get("replay_checkpoint_dir") or "").strip() or None
        self._replay_model_name = (replay_cfg.get("replay_model") or "").strip() or None
        if not self._replay_checkpoint_dir and bool(replay_cfg.get("enable", False)):
            self._replay_checkpoint_dir = os.path.join(
                str(config.trainer.default_local_dir),
                "replay_ckpt",
            )

        auto_start_replay_vllm = bool(
            replay_cfg.get("auto_start_replay_vllm", not self._replay_external_base_url),
        )
        self._replay_export_enable = bool(
            replay_cfg.get(
                "export_replay_checkpoint",
                bool(replay_cfg.get("enable", False))
                and (auto_start_replay_vllm or bool(self._replay_external_base_url)),
            )
        )
        self._replay_client = None
        self._replay_vllm_manager = None
        if (
            bool(replay_cfg.get("enable", False))
            and auto_start_replay_vllm
            and not self._replay_external_base_url
        ):
            # Use module-level ReplayVLLMServerManager (do not re-import here:
            # a conditional local import makes the name local for the whole
            # __init__, breaking aux_vllm when online_replay is disabled).
            replay_port = int(replay_cfg.get("replay_vllm_port", 8002))
            self._replay_external_base_url = f"http://127.0.0.1:{replay_port}/v1"
            replay_gpu = replay_cfg.get("replay_vllm_gpu")
            if replay_gpu is None and os.environ.get("REPLAY_VLLM_GPU") is not None:
                replay_gpu = int(os.environ["REPLAY_VLLM_GPU"])
            elif replay_gpu is None:
                # Training uses GPUs 0..n_gpus_per_node-1; default replay to the next GPU index.
                n_gpus = int(config.trainer.get("n_gpus_per_node", 1))
                replay_gpu = n_gpus
            self._replay_vllm_manager = ReplayVLLMServerManager(
                port=replay_port,
                gpu=int(replay_gpu) if replay_gpu is not None else None,
                tensor_parallel_size=int(replay_cfg.get("replay_vllm_tp", 1)),
                max_model_len=int(
                    replay_cfg.get("replay_vllm_max_model_len", config.data.get("max_prompt_length", 10000)),
                ),
                gpu_memory_utilization=float(
                    replay_cfg.get("replay_vllm_gpu_memory_utilization", 0.75),
                ),
                log_path=os.path.join(str(config.trainer.default_local_dir), "replay_vllm.log"),
                startup_timeout_s=int(replay_cfg.get("replay_vllm_startup_timeout_s", 900)),
            )

        if self._replay_external_base_url and self._replay_export_enable and not self._replay_checkpoint_dir:
            py_logger.warning(
                "external_vllm_base_url is set but replay_checkpoint_dir is empty; "
                "disabling replay checkpoint export",
            )
            self._replay_export_enable = False

        harness_opsdm_cfg = _task_cfg(config.get("harness", {}), "opsdm")
        self._replay_embedding_model = str(
            harness_opsdm_cfg.get("embedding_model", "BAAI/bge-m3"),
        )
        self._replay_retrieval_top_k = int(harness_opsdm_cfg.get("retrieval_top_k", 10))
        self._replay_per_query_top_k = int(harness_opsdm_cfg.get("per_query_top_k", 2))
        self._replay_similarity_threshold = float(
            harness_opsdm_cfg.get("similarity_threshold", 0.3),
        )
        self._final_memory_top_k = int(harness_opsdm_cfg.get("final_memory_top_k", 10))
        self._replay_embedder = None  # BGEEmbedder instance; unloaded after each step

        dpo_cfg = opsdm_cfg.get("dpo", {})
        self.dpo_enable = bool(dpo_cfg.get("enable", False))
        self.dpo_beta = float(dpo_cfg.get("beta", 0.1))
        self.dpo_loss_weight = float(dpo_cfg.get("loss_weight", 0.1))
        self.dpo_kl_weight = float(dpo_cfg.get("kl_weight", 1.0))

        # EMA teacher: θ_ref ← α·θ_ref + (1−α)·θ_student each step
        ema_cfg = opsdm_cfg.get("ema_teacher", {})
        self.ema_teacher_enable = bool(ema_cfg.get("enable", False))
        self.ema_teacher_alpha = float(ema_cfg.get("alpha", 0.995))

        # Importance weighting: weight chunks by teacher ops density
        iw_cfg = opsdm_cfg.get("importance_weighting", {})
        self.iw_enable = bool(iw_cfg.get("enable", False))
        self.iw_min_weight = float(iw_cfg.get("min_weight", 0.3))
        self.iw_ops_norm = float(iw_cfg.get("ops_norm", 5.0))

        if self.ema_teacher_enable:
            py_logger.info("EMA teacher enabled: alpha=%.4f", self.ema_teacher_alpha)
        if self.iw_enable:
            py_logger.info("Importance weighting enabled: min=%.2f, ops_norm=%.1f",
                           self.iw_min_weight, self.iw_ops_norm)
        if self.dpo_enable:
            py_logger.info(
                "DPO enabled: beta=%.4f, loss_weight=%.4f, kl_weight=%.4f; "
                "y_w comes from extra_info.teacher_memory_operations",
                self.dpo_beta, self.dpo_loss_weight, self.dpo_kl_weight,
            )
        if self.online_student_replay_enable:
            py_logger.info(
                "Online student replay enabled: max_prior_chunks=%s max_tokens=%d temp=%.3f "
                "retrieve per_query_top_k=%d merged_top_k=%d threshold=%.2f embedder=%s "
                "embed_max_len=%d embed_device=%s group_by_episode=%s",
                self.online_student_replay_max_prior_chunks or "all",
                self.online_student_replay_max_tokens,
                self.online_student_replay_temperature,
                self._replay_per_query_top_k,
                self._replay_retrieval_top_k,
                self._replay_similarity_threshold,
                self._replay_embedding_model,
                self._replay_embedding_max_length,
                self._replay_embedding_device or "auto",
                self.online_student_replay_group_by_episode,
            )
            if self._replay_external_base_url:
                py_logger.info(
                    "Online replay concurrency=%d health_wait=%.0fs",
                    self.online_student_replay_concurrency,
                    self._replay_health_wait_s,
                )
                if self._replay_vllm_manager is not None:
                    py_logger.info(
                        "Online replay: auto-managed vLLM at %s (export dir=%s)",
                        self._replay_external_base_url,
                        self._replay_checkpoint_dir,
                    )
                else:
                    py_logger.info(
                        "Online replay uses external vLLM at %s (export=%s dir=%s)",
                        self._replay_external_base_url,
                        self._replay_export_enable,
                        self._replay_checkpoint_dir,
                    )
            else:
                py_logger.info(
                    "Online replay uses colocated actor rollout vLLM (set "
                    "opsdm.online_student_replay.external_vllm_base_url for dedicated replay server)",
                )

        mcq_val_cfg = opsdm_cfg.get("mcq_val", {})
        self.mcq_val_enable = bool(mcq_val_cfg.get("enable", False))
        self.mcq_val_batch_size = max(
            1,
            int(mcq_val_cfg.get("batch_size", mcq_val_cfg.get("workers", 8))),
        )
        self.mcq_val_memory_schema = str(mcq_val_cfg.get("memory_schema", "structured"))
        self.mcq_val_chunk_soft_overflow = int(mcq_val_cfg.get("chunk_soft_overflow", 512))
        self.mcq_val_mem_max_tokens = int(
            mcq_val_cfg.get("mem_max_tokens", self.online_student_replay_max_tokens),
        )
        self.mcq_val_mem_temperature = float(mcq_val_cfg.get("mem_temperature", 0.0))
        self.mcq_val_answer_max_tokens = int(mcq_val_cfg.get("answer_max_tokens", 512))
        self._mcq_val_samples = []
        mcq_val_path = str(mcq_val_cfg.get("data_path") or "").strip()
        if self.mcq_val_enable and mcq_val_path:
            if os.path.exists(mcq_val_path):
                from eval.schema import iter_jsonl
                from eval.context_resolve import default_memagent_data_paths

                max_samples = int(mcq_val_cfg.get("max_samples", -1))
                for i, row in enumerate(iter_jsonl(mcq_val_path)):
                    if 0 <= max_samples <= i:
                        break
                    self._mcq_val_samples.append(row)
                paths = default_memagent_data_paths()
                self._mcq_val_contexts_32k = str(
                    mcq_val_cfg.get("contexts_32k") or paths.contexts_32k,
                )
                self._mcq_val_contexts_128k = str(
                    mcq_val_cfg.get("contexts_128k") or paths.contexts_128k,
                )
                self._mcq_val_questions_32k_csv = str(
                    mcq_val_cfg.get("questions_32k_csv") or paths.questions_32k_csv,
                )
                self._mcq_val_questions_128k_csv = str(
                    mcq_val_cfg.get("questions_128k_csv") or paths.questions_128k_csv,
                )
                py_logger.info(
                    "MCQ val enabled: %d samples from %s (batch_size=%d, val_kwargs.n=%s)",
                    len(self._mcq_val_samples),
                    mcq_val_path,
                    self.mcq_val_batch_size,
                    self.config.actor_rollout_ref.rollout.val_kwargs.get("n", 1),
                )
            else:
                py_logger.warning("MCQ val enabled but data_path not found: %s", mcq_val_path)
        elif self.mcq_val_enable:
            py_logger.warning("MCQ val enabled but opsdm.mcq_val.data_path is empty")

        aux_cfg = opsdm_cfg.get("auxiliary_vllm", {})
        self._aux_vllm_enable = bool(aux_cfg.get("enable", False))
        self._aux_model_path = (aux_cfg.get("model_path") or "").strip()
        self._aux_model_name = (aux_cfg.get("model_name") or "").strip() or None
        if not self._aux_model_name and self._aux_model_path:
            self._aux_model_name = os.path.basename(self._aux_model_path.rstrip("/"))
        self._aux_vllm_port = int(aux_cfg.get("port", 8003))
        self._aux_cuda_visible_devices = (
            aux_cfg.get("cuda_visible_devices")
            or aux_cfg.get("harness_cuda_visible_devices")
            or aux_cfg.get("replay_cuda_visible_devices")
            or "0,1,2,3"
        ).strip()
        self._aux_tensor_parallel_size = int(
            aux_cfg.get("tensor_parallel_size")
            or aux_cfg.get("harness_tensor_parallel_size")
            or aux_cfg.get("replay_tensor_parallel_size")
            or 4
        )
        self._aux_max_model_len = int(aux_cfg.get("max_model_len", config.data.get("max_prompt_length", 10000)))
        self._aux_gpu_memory_util = float(aux_cfg.get("gpu_memory_utilization", 0.5))
        self._aux_startup_timeout_s = int(aux_cfg.get("startup_timeout_s", 900))
        self._aux_gpu_clear_timeout_s = float(
            aux_cfg.get(
                "gpu_clear_timeout_s",
                aux_cfg.get("gpu_clear_wait_s", 120.0),
            ),
        )
        self._aux_vllm_manager: ReplayVLLMServerManager | None = None
        self._aux_vllm_active = False
        self._aux_vllm_gpu_baseline_mib: dict[int, int] = {}
        if self._aux_vllm_enable:
            if not self._aux_model_path or not os.path.isdir(self._aux_model_path):
                raise FileNotFoundError(
                    f"opsdm.auxiliary_vllm.enable=true but model_path not found: {self._aux_model_path!r}",
                )
            aux_log = os.path.join(str(config.trainer.default_local_dir), "aux_vllm.log")
            os.makedirs(os.path.dirname(os.path.abspath(aux_log)), exist_ok=True)
            self._aux_vllm_manager = ReplayVLLMServerManager(
                port=self._aux_vllm_port,
                max_model_len=self._aux_max_model_len,
                gpu_memory_utilization=self._aux_gpu_memory_util,
                log_path=aux_log,
                startup_timeout_s=self._aux_startup_timeout_s,
                served_model_name=self._aux_model_name,
            )
            py_logger.info(
                "Auxiliary vLLM enabled: model=%s gpus=%s tp=%d util=%.2f port=%d",
                self._aux_model_path,
                self._aux_cuda_visible_devices,
                self._aux_tensor_parallel_size,
                self._aux_gpu_memory_util,
                self._aux_vllm_port,
            )

        py_logger.info("OPSDM trainer ready (chunk-level independent samples)")

    def _episode_batch_sampler_enabled(self) -> bool:
        return bool(self.config.data.get("episode_batch_sampler", {}).get("enable", False))

    def _create_dataloader(self, train_dataset=None, val_dataset=None, collate_fn=None, train_sampler=None):
        if train_sampler is None and self._episode_batch_sampler_enabled():
            from opsdm.dataset_util import create_rl_dataset

            if train_dataset is None:
                train_dataset = create_rl_dataset(
                    self.config.data.train_files,
                    self.config.data,
                    self.tokenizer,
                    self.processor,
                    max_samples=self.config.data.get("train_max_samples", -1),
                )
            self.train_dataset = train_dataset
            from opsdm.episode_batch_sampler import EpisodeContextBatchSampler

            train_sampler = EpisodeContextBatchSampler(train_dataset, self.config.data)
            py_logger.info(
                "Using EpisodeContextBatchSampler (same-context batches, random chunk positions)",
            )
        super()._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

    def _reset_opsdm_harness_client(self) -> None:
        self.harness_clf = None
        self.harness_client = None

    def _bind_harness_to_auxiliary_vllm(self) -> None:
        if self._aux_vllm_manager is None:
            raise RuntimeError("auxiliary vLLM manager is not initialized")
        self._reset_opsdm_harness_client()
        self._harness_base_url = self._aux_vllm_manager.base_url

    def _start_auxiliary_vllm(self) -> None:
        """Launch auxiliary vLLM for MemoryHarness."""
        if not self._aux_vllm_enable or self._aux_vllm_manager is None:
            return
        if self._aux_vllm_manager.is_running():
            if self._aux_vllm_manager.is_healthy():
                py_logger.info("Auxiliary vLLM already running at %s", self._aux_vllm_manager.base_url)
                self._aux_vllm_active = True
                self._bind_harness_to_auxiliary_vllm()
                return
            py_logger.warning("Auxiliary vLLM unhealthy; restarting")
            self._aux_vllm_manager.stop()

        self._aux_vllm_manager.cuda_visible_devices = self._aux_cuda_visible_devices
        self._aux_vllm_manager.tensor_parallel_size = self._aux_tensor_parallel_size
        self._aux_vllm_manager.gpu_memory_utilization = self._aux_gpu_memory_util
        self._aux_vllm_gpu_baseline_mib = ReplayVLLMServerManager.snapshot_gpu_memory_mib(
            self._aux_cuda_visible_devices,
        )
        py_logger.info(
            "Aux GPU memory baseline before 14B start: %s",
            self._aux_vllm_gpu_baseline_mib,
        )
        py_logger.info(
            "Starting auxiliary vLLM gpus=%s tp=%d util=%.2f model=%s",
            self._aux_cuda_visible_devices,
            self._aux_tensor_parallel_size,
            self._aux_gpu_memory_util,
            self._aux_model_path,
        )
        self._aux_vllm_manager.restart(self._aux_model_path)
        self._aux_vllm_active = True
        self._bind_harness_to_auxiliary_vllm()

    def _wait_auxiliary_vllm_gpu_cleared(self) -> None:
        """Block until auxiliary vLLM exits and its GPUs are free."""
        if not self._aux_vllm_enable or self._aux_vllm_manager is None:
            return
        timeout_s = max(30.0, float(self._aux_gpu_clear_timeout_s))
        if self._aux_vllm_manager.is_running():
            py_logger.warning("Auxiliary vLLM still running while waiting for shutdown")
            self._aux_vllm_manager.stop(wait_timeout_s=timeout_s)
        self._aux_vllm_manager.wait_until_fully_stopped(timeout_s=timeout_s)
        self._aux_vllm_manager.wait_for_gpu_memory_clear(
            cuda_visible_devices=self._aux_cuda_visible_devices,
            timeout_s=timeout_s,
            baseline_mib=self._aux_vllm_gpu_baseline_mib or None,
            tolerance_mib=1024,
        )

    def _stop_auxiliary_vllm(self, *, wait_gpu_clear: bool = False) -> None:
        if not self._aux_vllm_enable:
            return
        if self._aux_vllm_manager is not None and self._aux_vllm_manager.is_running():
            py_logger.info("Stopping auxiliary vLLM")
            self._aux_vllm_manager.stop(
                wait_timeout_s=max(30.0, float(self._aux_gpu_clear_timeout_s)),
            )
        self._aux_vllm_active = False
        self._reset_opsdm_harness_client()
        if wait_gpu_clear:
            self._wait_auxiliary_vllm_gpu_cleared()

    def _ensure_harness_ready(self):
        if self.harness_clf is not None:
            return
        if self._aux_vllm_active:
            from openai import OpenAI

            self._bind_harness_to_auxiliary_vllm()
            self.harness_client = OpenAI(api_key="EMPTY", base_url=self._harness_base_url.rstrip("/"))
            model_name = self._aux_model_name or self._harness_model_name
            try:
                registered = [m.id for m in self.harness_client.models.list().data]
                if registered and model_name not in registered:
                    model_name = registered[0]
            except Exception:
                pass
            self._opsdm_replay_model_name = model_name
            task_cfg = _task_cfg(self._harness_cfg, "opsdm")
            enable_thinking = self.teacher_enable_thinking
            self.harness_clf = MemoryHarness(
                client=self.harness_client,
                model=model_name,
                temperature=float(task_cfg.get("temperature", 0.1)),
                enable_thinking=enable_thinking,
            )
            py_logger.info(
                "MemoryHarness ready (auxiliary vLLM) model=%s at %s",
                model_name,
                self._harness_base_url,
            )
            return
        if self.benchmark != "opsdm":
            super()._ensure_harness_ready()
            return
        from openai import OpenAI

        if self.harness_client is None:
            base_url = self._harness_base_url or f"http://localhost:{self._harness_vllm_port}/v1"
            self.harness_client = OpenAI(api_key="EMPTY", base_url=base_url)

        model_name = self._harness_model_name
        try:
            registered = [m.id for m in self.harness_client.models.list().data]
            if registered and model_name not in registered:
                model_name = registered[0]
        except Exception:
            pass

        self._opsdm_replay_model_name = model_name
        task_cfg = _task_cfg(self._harness_cfg, "opsdm")
        enable_thinking = self.teacher_enable_thinking
        self.harness_clf = MemoryHarness(
            client=self.harness_client,
            model=model_name,
            temperature=float(task_cfg.get("temperature", 0.1)),
            enable_thinking=enable_thinking,
        )
        py_logger.info(
            "MemoryHarness ready model=%s at %s",
            model_name,
            self._harness_base_url,
        )

    def _run_opsdm_harness_batch(
        self,
        extra_infos: list,
        student_responses: list[str],
    ) -> list[Optional[dict]]:
        self._ensure_harness_ready()
        n = len(extra_infos)
        results: list[Optional[dict]] = [None] * n

        def _one(i: int) -> tuple[int, Optional[dict]]:
            extra = extra_infos[i] or {}
            chunk_text = extra.get("chunk_text", "")
            retrieved = extra.get("retrieved_context", "")
            if not chunk_text:
                return i, None
            try:
                linked_mcqs = extra.get("chunk_linked_mcqs") or []
                out = self.harness_clf.predict(
                    retrieved_context=retrieved,
                    chunk_text=chunk_text,
                    student_response=student_responses[i] if i < len(student_responses) else "",
                    linked_mcqs=linked_mcqs,
                )
                return i, out
            except Exception as exc:
                py_logger.warning("OPSDM harness failed i=%d: %s", i, exc)
                return i, None

        workers = min(self.harness_workers, max(1, n))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_one, i) for i in range(n)]
            for f in as_completed(futs):
                idx, res = f.result()
                results[idx] = res

        n_ok = sum(1 for r in results if r is not None)
        py_logger.info("OPSDM harness: all %d/%d jobs finished", n_ok, n)
        return results

    @staticmethod
    def _normalize_extra_info(extra) -> dict:
        if extra is None:
            return {}
        if hasattr(extra, "item"):
            try:
                extra = extra.item()
            except Exception:
                pass
        return extra if isinstance(extra, dict) else {}

    @staticmethod
    def _resolve_replay_embedding_device(replay_cfg: dict) -> str | None:
        dev = replay_cfg.get("embedding_device")
        if dev is not None and str(dev).strip():
            dev = str(dev).strip()
            if dev.isdigit():
                return f"cuda:{dev}"
            return dev
        gpu_id = replay_cfg.get("embedding_gpu_id")
        if gpu_id is not None:
            return f"cuda:{int(gpu_id)}"
        env_gpu = os.environ.get("REPLAY_EMBEDDING_GPU") or os.environ.get("EMBEDDING_GPU")
        if env_gpu is not None and str(env_gpu).strip():
            return f"cuda:{int(env_gpu)}"
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda:0"
        except Exception:
            pass
        return None

    def _ensure_replay_embedder(self):
        """Lazy-load BGE for online replay retrieval (caller must hold ``_replay_embed_lock``)."""
        if self._replay_embedder is not None:
            return self._replay_embedder.encode
        from data_prep.embeddings import BGEEmbedder

        py_logger.info(
            "Loading BGE embedder for online replay: %s device=%s max_len=%d batch=%d",
            self._replay_embedding_model,
            self._replay_embedding_device or "auto",
            self._replay_embedding_max_length,
            self._replay_embedding_batch_size,
        )
        self._replay_embedder = BGEEmbedder(
            self._replay_embedding_model,
            max_length=self._replay_embedding_max_length,
            encode_batch_size=self._replay_embedding_batch_size,
            devices=self._replay_embedding_device,
        )
        return self._replay_embedder.encode

    def _unload_replay_embedder(self):
        """Release BGE embedder from GPU to free memory for training."""
        with self._replay_embed_lock:
            if self._replay_embedder is not None:
                self._replay_embedder.unload()
                self._replay_embedder = None

    def _encode_replay_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        with self._replay_embed_lock:
            encode = self._ensure_replay_embedder()
            return encode(texts)

    def _warm_chunk_emb_cache(
        self,
        chunk_texts: list[str],
        *,
        extras: list[dict] | None = None,
        cache: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """Batch-encode chunk texts once per episode (same as data prep ``encode(plan.chunk_texts)``)."""
        preloaded: dict[str, np.ndarray] = dict(cache or {})
        if extras:
            for extra in extras:
                current = str(extra.get("chunk_text") or "").strip()
                stored = load_stored_chunk_embedding(extra)
                if current and stored is not None:
                    preloaded[current] = stored
        return build_chunk_embedding_cache(
            chunk_texts,
            self._encode_replay_texts,
            preloaded=preloaded,
        )

    def _retrieve_bank_for_query(
        self,
        bank: MemoryBank,
        query_text: str,
        *,
        query_emb: np.ndarray | None = None,
        chunk_emb_cache: dict[str, np.ndarray] | None = None,
        retrieval_top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> tuple[str, list[int], list[float]]:
        """Multi-query retrieval: per user query top-k, dedup, cap at retrieval_top_k."""
        if not bank.entries:
            return EMPTY_RETRIEVED_CONTEXT, [], []
        query = (query_text or "").strip()
        if not query:
            return EMPTY_RETRIEVED_CONTEXT, [], []

        return retrieve_bank_with_user_queries(
            bank,
            query,
            self._encode_replay_texts,
            per_query_top_k=self._replay_per_query_top_k,
            similarity_threshold=(
                similarity_threshold
                if similarity_threshold is not None
                else self._replay_similarity_threshold
            ),
            merged_top_k=retrieval_top_k if retrieval_top_k is not None else self._replay_retrieval_top_k,
        )

    def _ensure_replay_client(self):
        """Lazy-init external vLLM client for online memory-prefix replay."""
        if self._replay_client is not None or not self._replay_external_base_url:
            return
        from openai import OpenAI

        from data_prep.student_replay_client import (
            StudentMemoryReplayClient,
            resolve_replay_model_id,
        )

        harness_cfg = self.config.get("harness", {})
        model_name = (
            self._replay_model_name
            or harness_cfg.get("model_name")
            or self.config.actor_rollout_ref.model.get("path", "student")
        )
        client = OpenAI(api_key="EMPTY", base_url=self._replay_external_base_url.rstrip("/"))
        model_name = resolve_replay_model_id(client, model_name)
        enable_thinking = bool(self.apply_chat_template_kwargs.get("enable_thinking", False))
        self._replay_client = StudentMemoryReplayClient(
            self._replay_external_base_url,
            model_name,
            temperature=self.online_student_replay_temperature,
            max_tokens=self.online_student_replay_max_tokens,
            enable_thinking=enable_thinking,
        )
        py_logger.info(
            "StudentMemoryReplayClient ready: model=%s base_url=%s",
            model_name,
            self._replay_external_base_url,
        )

    @staticmethod
    def _probe_replay_vllm_url(base_url: str, timeout_s: float = 30.0, poll_s: float = 2.0) -> bool:
        import urllib.error
        import urllib.request

        url = f"{base_url.rstrip('/')}/models"
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(url, timeout=5) as resp:
                    if resp.status == 200:
                        return True
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
            time.sleep(poll_s)
        return False

    def _wait_for_replay_vllm_ready(self, timeout_s: float | None = None) -> None:
        """Poll replay vLLM for up to ``timeout_s`` seconds before online replay sampling."""
        if not self._replay_external_base_url:
            return
        wait_s = self._replay_health_wait_s if timeout_s is None else float(timeout_s)
        t0 = time.time()

        if self._replay_vllm_manager is not None:
            if self._replay_vllm_manager.wait_for_healthy(wait_s):
                py_logger.info("Replay vLLM healthy after %.1fs", time.time() - t0)
                return
            if not self._replay_checkpoint_dir:
                raise RuntimeError("replay_checkpoint_dir is not configured")
            py_logger.warning(
                "Replay vLLM not healthy after %.0fs; restarting from %s",
                wait_s,
                self._replay_checkpoint_dir,
            )
            self._replay_vllm_manager.restart(
                self._replay_checkpoint_dir,
                wait_timeout_s=float(self._replay_vllm_manager.startup_timeout_s),
            )
            self._replay_client = None
            if self._replay_vllm_manager.wait_for_healthy(wait_s):
                py_logger.info("Replay vLLM healthy after restart (%.1fs)", time.time() - t0)
                return
            raise RuntimeError(
                f"Replay vLLM not healthy after {wait_s}s post-restart. "
                f"See {self._replay_vllm_manager.log_path}"
                f"{ReplayVLLMServerManager._tail_log(self._replay_vllm_manager.log_path)}",
            )

        if self._probe_replay_vllm_url(self._replay_external_base_url, wait_s):
            py_logger.info("External replay vLLM healthy after %.1fs", time.time() - t0)
            return
        raise RuntimeError(
            f"External replay vLLM at {self._replay_external_base_url} "
            f"not reachable after {wait_s}s",
        )

    def _seed_replay_checkpoint_if_needed(self) -> bool:
        """Bootstrap replay_ckpt from local MODEL_PATH before first FSDP export."""
        if not self._replay_checkpoint_dir or not self._replay_export_enable:
            return False
        from opsdm.replay_checkpoint_export import seed_replay_checkpoint_from_hf

        model_path = str(self.config.actor_rollout_ref.model.path)
        return seed_replay_checkpoint_from_hf(self._replay_checkpoint_dir, model_path)

    def _resolve_default_local_dir(self) -> str:
        checkpoint_folder = str(self.config.trainer.default_local_dir)
        if not os.path.isabs(checkpoint_folder):
            checkpoint_folder = os.path.join(os.getcwd(), checkpoint_folder)
        return checkpoint_folder

    def _global_step_folder(self) -> str:
        return os.path.join(self._resolve_default_local_dir(), f"global_step_{self.global_steps}")

    def _save_checkpoint(self):
        super()._save_checkpoint()
        if not self._replay_export_enable or not self._replay_checkpoint_dir:
            return
        from opsdm.replay_checkpoint_export import REPLAY_CKPT_SUBDIR, snapshot_replay_checkpoint

        step_replay_dir = os.path.join(self._global_step_folder(), REPLAY_CKPT_SUBDIR)
        if snapshot_replay_checkpoint(self._replay_checkpoint_dir, step_replay_dir):
            py_logger.info(
                "Saved replay checkpoint snapshot for step %d at %s",
                self.global_steps,
                step_replay_dir,
            )

    def _restore_replay_checkpoint_after_load(self) -> bool:
        """Restore active replay_ckpt from the resumed global_step folder."""
        if not self._replay_export_enable or not self._replay_checkpoint_dir:
            return False
        if self.global_steps <= 0:
            return False
        from opsdm.replay_checkpoint_export import restore_replay_checkpoint

        return restore_replay_checkpoint(
            self._global_step_folder(),
            self._replay_checkpoint_dir,
            global_step=self.global_steps,
        )

    def _restart_replay_vllm_if_needed(self) -> dict:
        """Restart managed replay vLLM to pick up the active replay checkpoint."""
        if not self._replay_export_enable or not self._replay_checkpoint_dir:
            return {}
        metrics: dict = {}
        if self._replay_vllm_manager is not None:
            restart_t0 = time.time()
            self._replay_vllm_manager.restart(self._replay_checkpoint_dir)
            self._replay_client = None
            metrics["timing/replay_vllm_restart_s"] = time.time() - restart_t0
            metrics["opsdm/replay_checkpoint_step"] = float(self.global_steps)
        return metrics

    def _prepare_replay_checkpoint_at_start(self) -> dict:
        """On resume, restore saved replay_ckpt; otherwise seed/export from FSDP."""
        if not self._replay_export_enable or not self._replay_checkpoint_dir:
            return {}

        if self._restore_replay_checkpoint_after_load():
            py_logger.info(
                "Restored replay checkpoint from %s for resumed step %d",
                self._global_step_folder(),
                self.global_steps,
            )
            metrics = self._restart_replay_vllm_if_needed()
            metrics["opsdm/replay_restored_from_checkpoint"] = 1.0
            return metrics

        seeded = self._seed_replay_checkpoint_if_needed()
        if seeded:
            py_logger.info(
                "Replay checkpoint seeded from MODEL_PATH=%s",
                self.config.actor_rollout_ref.model.path,
            )
        return self._export_replay_checkpoint()

    def _export_replay_checkpoint(self) -> dict:
        """Export current student weights and (re)start the replay vLLM server."""
        if not self._replay_export_enable or not self._replay_checkpoint_dir:
            return {}
        os.makedirs(self._replay_checkpoint_dir, exist_ok=True)
        t0 = time.time()
        metrics: dict = {}
        try:
            self.actor_rollout_wg.export_hf_replay_checkpoint(
                self._replay_checkpoint_dir,
                global_step=self.global_steps,
            )
            metrics["timing/replay_export_s"] = time.time() - t0
            metrics["opsdm/replay_checkpoint_step"] = float(self.global_steps)
            py_logger.info(
                "Exported replay checkpoint to %s (step %d, %.1fs)",
                self._replay_checkpoint_dir,
                self.global_steps,
                metrics["timing/replay_export_s"],
            )
        except Exception as exc:
            py_logger.warning("Replay checkpoint export failed: %s", exc)
            return {"opsdm/replay_export_failed": 1.0}

        if self._replay_vllm_manager is not None:
            restart_t0 = time.time()
            self._replay_vllm_manager.restart(self._replay_checkpoint_dir)
            self._replay_client = None
            metrics["timing/replay_vllm_restart_s"] = time.time() - restart_t0
        return metrics

    def _stop_replay_vllm(self) -> None:
        if self._replay_vllm_manager is not None:
            py_logger.info("Stopping managed replay vLLM")
            self._replay_vllm_manager.stop()

    def _student_chat_completion(self, user_text: str) -> str:
        """Call student model for memory-prefix replay.

        Uses a dedicated external vLLM when ``external_vllm_base_url`` is set;
        otherwise falls back to the colocated actor rollout vLLM.
        """
        if self._replay_external_base_url:
            self._ensure_replay_client()
            return self._replay_client.generate_memory_operations(user_text)

        self._ensure_harness_ready()
        replay_model = getattr(self, "_opsdm_replay_model_name", self._harness_model_name)
        kwargs = {}
        body = vllm_extra_body(
            bool(self.apply_chat_template_kwargs.get("enable_thinking", False)),
            model=replay_model,
        )
        if body:
            kwargs["extra_body"] = body
        resp = self.harness_client.chat.completions.create(
            model=replay_model,
            messages=[{"role": "user", "content": user_text}],
            max_tokens=self.online_student_replay_max_tokens,
            temperature=self.online_student_replay_temperature,
            **kwargs,
        )
        text = (resp.choices[0].message.content or "").strip()
        # Always strip thinking traces regardless of enable_thinking flag
        text = strip_think(text)
        return text

    def _student_val_completion(
        self,
        user_text: str,
        *,
        max_tokens: int,
        temperature: float | None = None,
    ) -> str:
        """Student rollout for MCQ validation (memory chunks or final answer)."""
        val_kwargs = self.config.actor_rollout_ref.rollout.val_kwargs
        if temperature is None:
            temperature = float(val_kwargs.get("temperature", 0.0))

        if self._replay_external_base_url:
            self._ensure_replay_client()
            return self._replay_client.generate_memory_operations(user_text)

        self._ensure_harness_ready()
        replay_model = getattr(self, "_opsdm_replay_model_name", self._harness_model_name)
        kwargs = {}
        body = vllm_extra_body(
            bool(self.apply_chat_template_kwargs.get("enable_thinking", False)),
            model=replay_model,
        )
        if body:
            kwargs["extra_body"] = body
        resp = self.harness_client.chat.completions.create(
            model=replay_model,
            messages=[{"role": "user", "content": user_text}],
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs,
        )
        text = (resp.choices[0].message.content or "").strip()
        # Always strip thinking traces regardless of enable_thinking flag
        text = strip_think(text)
        return text

    @staticmethod
    def _verl_val_metric_dict(
        data_sources: list[str],
        sample_uids: list[str],
        reward_extra_infos_dict: dict[str, list],
    ) -> dict[str, float]:
        from verl.trainer.ppo.metric_utils import process_validation_metrics

        data_src2var2metric2val = process_validation_metrics(
            data_sources, sample_uids, reward_extra_infos_dict,
        )
        metric_dict: dict[str, float] = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max(int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys())
                for metric_name, metric_val in metric2val.items():
                    if (
                        var_name == core_var
                        and any(metric_name.startswith(pfx) for pfx in ("mean", "maj", "best"))
                        and f"@{n_max}" in metric_name
                    ):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    metric_dict[f"{metric_sec}/{data_source}/{var_name}/{metric_name}"] = metric_val
        return metric_dict

    def _eval_one_mcq_val_sample(self, sample, encode) -> dict:
        from data_prep.opsdm_context import build_episode_chunk_plan, make_count_tokens_fn
        from eval.context_resolve import resolve_eval_turns
        from eval.opsdm_runner import FINAL_ANSWER, prepare_final_qa_memory, retrieve_memory_for_question
        from eval.scoring import parse_prediction_boxed, score_sample

        count_tokens = make_count_tokens_fn(self.tokenizer)
        task_cfg = _task_cfg(self._harness_cfg, "opsdm")
        chunk_tokens = int(task_cfg.get("chunk_tokens", 2048))
        similarity_threshold = float(task_cfg.get("similarity_threshold", 0.3))
        final_memory_top_k = int(task_cfg.get("final_memory_top_k", 10))
        memory_schema = self.mcq_val_memory_schema

        turns = resolve_eval_turns(
            context=sample.context,
            extra_info=sample.extra_info,
            contexts_32k=self._mcq_val_contexts_32k,
            contexts_128k=self._mcq_val_contexts_128k,
            questions_32k_csv=self._mcq_val_questions_32k_csv,
            questions_128k_csv=self._mcq_val_questions_128k_csv,
        )
        plan = build_episode_chunk_plan(
            turns,
            count_tokens,
            chunk_tokens=chunk_tokens,
            chunk_soft_overflow=self.mcq_val_chunk_soft_overflow,
        )

        bank = MemoryBank(memory_schema=memory_schema)
        for chunk_idx, _turn_indices in enumerate(plan.turn_groups):
            chunk_text = plan.chunk_texts[chunk_idx]
            _retrieved_idx, _retrieved_scores, retrieved_context = bank.retrieve_by_user_queries(
                chunk_text,
                encode,
                per_query_top_k=int(task_cfg.get("per_query_top_k", 2)),
                similarity_threshold=similarity_threshold,
                merged_top_k=int(task_cfg.get("retrieval_top_k", 10)),
            )
            user_prompt = format_student_user_prompt(
                memory_schema,
                retrieved_context=retrieved_context,
                chunk_text=chunk_text,
            )
            raw = self._student_val_completion(
                user_prompt,
                max_tokens=self.mcq_val_mem_max_tokens,
                temperature=self.mcq_val_mem_temperature,
            )
            bank.apply_from_response_tracked(raw)

        q_query = f"{sample.question.strip()}\n\n{sample.options.strip()}".strip()
        _final_idx, _final_scores, memory_for_qa = retrieve_memory_for_question(
            bank,
            q_query,
            encode,
            top_k=final_memory_top_k,
            similarity_threshold=similarity_threshold,
            retrieval_format="summary",
        )
        memory_for_qa = prepare_final_qa_memory(memory_for_qa)
        final_prompt = FINAL_ANSWER.format(
            prompt=sample.question,
            options=sample.options,
            memory=memory_for_qa,
        )

        val_kwargs = self.config.actor_rollout_ref.rollout.val_kwargs
        val_n = max(1, int(val_kwargs.get("n", 1)))
        answer_temp = float(val_kwargs.get("temperature", 0.0))
        preds: list[str] = []
        for _ in range(val_n):
            pred_raw = self._student_val_completion(
                final_prompt,
                max_tokens=self.mcq_val_answer_max_tokens,
                temperature=answer_temp,
            )
            preds.append(parse_prediction_boxed(pred_raw, options_text=sample.options))

        correct = any(
            score_sample(p, sample.ground_truths, sample.metric_kind, sample.options)
            for p in preds if p
        )
        return {
            "acc": float(correct),
            "pred": preds[-1] if preds else "",
            "data_source": sample.data_source or "personamem",
            "uid": str(sample.index),
        }

    def _validate_mcq(self) -> dict:
        if not self._mcq_val_samples:
            return {}

        py_logger.info(
            "=== MCQ validation started (step %d, %d samples) ===",
            self.global_steps,
            len(self._mcq_val_samples),
        )
        t0 = time.time()
        # Thread-safe: MCQ val runs samples in parallel; share locked encode path.
        encode = self._encode_replay_texts
        results: list[dict] = []

        def _run(idx: int) -> tuple[int, dict]:
            try:
                return idx, self._eval_one_mcq_val_sample(self._mcq_val_samples[idx], encode)
            except Exception as exc:
                py_logger.warning("MCQ val failed idx=%d: %s", idx, exc)
                sample = self._mcq_val_samples[idx]
                return idx, {
                    "acc": 0.0,
                    "pred": "",
                    "data_source": sample.data_source or "personamem",
                    "uid": str(sample.index),
                }

        with ThreadPoolExecutor(max_workers=self.mcq_val_batch_size) as pool:
            for idx, res in pool.map(_run, range(len(self._mcq_val_samples))):
                results.append(res)

        accs = [float(r["acc"]) for r in results]
        data_sources = [str(r["data_source"]) for r in results]
        uids = [str(r["uid"]) for r in results]
        preds = [str(r.get("pred", "")) for r in results]
        reward_extra_infos_dict = {
            "acc": accs,
            "reward": accs,
            "pred": preds,
        }
        metric_dict = self._verl_val_metric_dict(data_sources, uids, reward_extra_infos_dict)
        mean_acc = float(np.mean(accs)) if accs else 0.0
        metric_dict["val-opsdm/mcq_acc"] = mean_acc
        metric_dict["val-opsdm/mcq_n"] = float(len(accs))
        metric_dict["val-opsdm/mcq_correct"] = float(sum(accs))
        metric_dict["timing/mcq_val_s"] = time.time() - t0

        py_logger.info(
            "MCQ val done: acc=%.4f (%d/%d) in %.1fs",
            mean_acc,
            int(sum(accs)),
            len(accs),
            metric_dict["timing/mcq_val_s"],
        )
        self._unload_replay_embedder()
        self.checkpoint_manager.update_weights()
        return metric_dict

    def _validate(self, merged: bool = False):
        if self.mcq_val_enable and self._mcq_val_samples:
            return self._validate_mcq(), {}, {}
        return super()._validate(merged=merged)

    @staticmethod
    def _merge_val_metrics(*metric_dicts: Optional[dict]) -> dict:
        out: dict = {}
        for d in metric_dicts:
            if d:
                out.update(d)
        return out

    @staticmethod
    def _episode_replay_key(extra: dict) -> str:
        return str(
            extra.get("shared_context_id")
            or extra.get("episode_id")
            or extra.get("line_idx")
            or id(extra),
        )

    @staticmethod
    def _normalize_prior_chunk_texts(extra: dict) -> list[str]:
        prior_chunks = extra.get("prior_chunk_texts") or []
        if hasattr(prior_chunks, "tolist"):
            prior_chunks = prior_chunks.tolist()
        prior_chunks = [str(x) for x in prior_chunks if str(x).strip()]
        return prior_chunks

    def _replay_prior_chunk_range(
        self,
        bank: MemoryBank,
        prior_chunks: list[str],
        start_idx: int,
        end_idx: int,
        *,
        memory_schema: str,
        retrieval_top_k: int,
        similarity_threshold: float,
        chunk_emb_cache: dict[str, np.ndarray],
    ) -> tuple[MemoryBank, int]:
        n_replayed = 0
        for prior_chunk_text in prior_chunks[start_idx:end_idx]:
            query_emb = chunk_emb_cache.get(prior_chunk_text)
            retrieved_context, _, _ = self._retrieve_bank_for_query(
                bank,
                prior_chunk_text,
                query_emb=query_emb,
                chunk_emb_cache=chunk_emb_cache,
                retrieval_top_k=retrieval_top_k,
                similarity_threshold=similarity_threshold,
            )
            user_prompt = format_student_user_prompt(
                memory_schema,
                retrieved_context=retrieved_context,
                chunk_text=prior_chunk_text,
            )
            response = self._student_chat_completion(user_prompt)
            bank.apply_from_response_tracked(response)
            n_replayed += 1
        return bank, n_replayed

    def _build_replay_for_chunk(
        self,
        extra: dict,
        *,
        episode_state: _EpisodeReplayState | None = None,
        use_incremental: bool = False,
        chunk_emb_cache: dict[str, np.ndarray] | None = None,
    ) -> tuple[_ReplayChunkResult, _EpisodeReplayState | None, int]:
        """Replay priors and retrieve memory for one chunk.

        Returns (result, updated_episode_state, n_llm_calls).
        """
        prior_chunks = self._normalize_prior_chunk_texts(extra)
        if self.online_student_replay_max_prior_chunks > 0:
            prior_chunks = prior_chunks[-self.online_student_replay_max_prior_chunks:]

        current_chunk_text = str(extra.get("chunk_text") or "").strip()
        retrieval_top_k = self._replay_retrieval_top_k
        similarity_threshold = self._replay_similarity_threshold
        memory_schema = str(extra.get("memory_schema") or "flat")

        if chunk_emb_cache is None:
            chunk_emb_cache = self._warm_chunk_emb_cache(
                prior_chunks + ([current_chunk_text] if current_chunk_text else []),
                extras=[extra],
            )
        elif current_chunk_text and current_chunk_text not in chunk_emb_cache:
            stored = load_stored_chunk_embedding(extra)
            if stored is not None:
                chunk_emb_cache[current_chunk_text] = stored
            else:
                chunk_emb_cache = self._warm_chunk_emb_cache(
                    [current_chunk_text],
                    cache=chunk_emb_cache,
                )

        n_llm_calls = 0
        if use_incremental and episode_state is not None:
            bank = episode_state.bank
            start_idx = episode_state.prepared_count
            chunk_emb_cache = episode_state.chunk_emb_cache
        elif use_incremental:
            bank = MemoryBank(memory_schema=memory_schema)
            start_idx = 0
            episode_state = _EpisodeReplayState(
                prepared_count=0,
                bank=bank,
                memory_schema=memory_schema,
                chunk_emb_cache=chunk_emb_cache,
            )
        else:
            bank = MemoryBank(memory_schema=memory_schema)
            start_idx = 0
            episode_state = None

        bank, n_replayed = self._replay_prior_chunk_range(
            bank,
            prior_chunks,
            start_idx,
            len(prior_chunks),
            memory_schema=memory_schema,
            retrieval_top_k=retrieval_top_k,
            similarity_threshold=similarity_threshold,
            chunk_emb_cache=chunk_emb_cache,
        )
        n_llm_calls += n_replayed

        retrieved_context, indices, scores = self._retrieve_bank_for_query(
            bank,
            current_chunk_text,
            query_emb=chunk_emb_cache.get(current_chunk_text),
            chunk_emb_cache=chunk_emb_cache,
            retrieval_top_k=retrieval_top_k,
            similarity_threshold=similarity_threshold,
        )

        if episode_state is not None:
            episode_state.prepared_count = len(prior_chunks)
            episode_state.bank = bank
            episode_state.chunk_emb_cache = chunk_emb_cache

        return (
            _ReplayChunkResult(
                retrieved_context=retrieved_context,
                n_replayed=n_replayed,
                retrieved_indices=indices,
                retrieved_scores=scores,
                bank_size=len(bank.entries),
            ),
            episode_state,
            n_llm_calls,
        )

    def _replay_prior_chunks_for_extra(
        self,
        extra: dict,
    ) -> tuple[str, int, list[int], list[float], int]:
        result, _, _ = self._build_replay_for_chunk(extra, use_incremental=False)
        return (
            result.retrieved_context,
            result.n_replayed,
            result.retrieved_indices,
            result.retrieved_scores,
            result.bank_size,
        )

    def _process_replay_episode_items(
        self,
        items: list[tuple[int, dict, int]],
        *,
        use_incremental: bool,
    ) -> list[tuple[int, dict, int, _ReplayChunkResult, int, int]]:
        """Replay all chunks for one episode (sequential state). Returns rows with cache hits."""
        chunk_cache: dict[tuple[str, int], _ReplayChunkResult] = {}
        episode_state: _EpisodeReplayState | None = None
        rows: list[tuple[int, dict, int, _ReplayChunkResult, int, int]] = []

        episode_chunk_texts = chunk_texts_for_episode_items(
            items,
            normalize_prior_chunk_texts=self._normalize_prior_chunk_texts,
        )
        chunk_emb_cache = self._warm_chunk_emb_cache(
            episode_chunk_texts,
            extras=[extra for _, extra, _ in items],
        )

        for batch_idx, extra, chunk_idx in items:
            ep_key = self._episode_replay_key(extra)
            cache_key = (ep_key, chunk_idx)
            if cache_key in chunk_cache:
                result = chunk_cache[cache_key]
                rows.append((batch_idx, extra, chunk_idx, result, 0, 1))
                continue
            result, episode_state, calls = self._build_replay_for_chunk(
                extra,
                episode_state=episode_state if use_incremental else None,
                use_incremental=use_incremental,
                chunk_emb_cache=chunk_emb_cache,
            )
            chunk_cache[cache_key] = result
            rows.append((batch_idx, extra, chunk_idx, result, calls, 0))
        return rows

    def _process_replay_single_item(
        self,
        batch_idx: int,
        extra: dict,
        chunk_idx: int,
    ) -> tuple[int, dict, int, _ReplayChunkResult, int, int]:
        prior_chunks = self._normalize_prior_chunk_texts(extra)
        current = str(extra.get("chunk_text") or "").strip()
        chunk_emb_cache = self._warm_chunk_emb_cache(
            prior_chunks + ([current] if current else []),
            extras=[extra],
        )
        result, _, calls = self._build_replay_for_chunk(
            extra,
            use_incremental=False,
            chunk_emb_cache=chunk_emb_cache,
        )
        return batch_idx, extra, chunk_idx, result, calls, 0

    def _group_replay_work_by_episode(
        self,
        work_items: list[tuple[int, dict, int]],
    ) -> dict[str, list[tuple[int, dict, int]]]:
        """Partition batch work by context; each episode list is sorted by chunk_idx."""
        by_episode: dict[str, list[tuple[int, dict, int]]] = {}
        for item in work_items:
            ep_key = self._episode_replay_key(item[1])
            by_episode.setdefault(ep_key, []).append(item)
        for items in by_episode.values():
            items.sort(key=lambda x: x[2])
        return by_episode

    def _run_online_replay_work(
        self,
        work_items: list[tuple[int, dict, int]],
        *,
        use_incremental: bool,
    ) -> list[tuple[int, dict, int, _ReplayChunkResult, int, int]]:
        """Replay grouped by context so memory banks never cross episodes."""
        by_episode = self._group_replay_work_by_episode(work_items)
        if not by_episode:
            return []

        concurrency = self.online_student_replay_concurrency
        episode_groups = list(by_episode.values())

        if concurrency <= 1 or len(episode_groups) <= 1:
            rows: list[tuple[int, dict, int, _ReplayChunkResult, int, int]] = []
            for items in episode_groups:
                rows.extend(
                    self._process_replay_episode_items(items, use_incremental=use_incremental),
                )
            return rows

        workers = min(concurrency, len(episode_groups))
        rows: list[tuple[int, dict, int, _ReplayChunkResult, int, int]] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(
                    self._process_replay_episode_items,
                    items,
                    use_incremental=use_incremental,
                )
                for items in episode_groups
            ]
            for fut in as_completed(futs):
                rows.extend(fut.result())
        return rows

    def _apply_online_student_replay(self, batch: DataProto) -> dict:
        if not self.online_student_replay_enable:
            return {"opsdm/online_replay_enabled": 0.0}
        if self._replay_external_base_url:
            self._wait_for_replay_vllm_ready()
        raw_prompts = batch.non_tensor_batch.get("raw_prompt")
        extra_infos = batch.non_tensor_batch.get("extra_info")
        if raw_prompts is None or extra_infos is None:
            return {"opsdm/online_replay_enabled": 1.0, "opsdm/online_replay_applied": 0.0}

        new_prompts = list(raw_prompts)
        new_extras = list(extra_infos)
        n_applied = 0
        n_replayed_total = 0
        n_llm_calls = 0
        n_llm_calls_saved = 0
        n_chunk_cache_hits = 0

        use_incremental = (
            self.online_student_replay_group_by_episode
            and self.online_student_replay_max_prior_chunks <= 0
        )

        work_items: list[tuple[int, dict, int]] = []
        for i, raw_extra in enumerate(new_extras):
            extra = dict(self._normalize_extra_info(raw_extra))
            chunk_text = str(extra.get("chunk_text") or "").strip()
            if not chunk_text:
                continue
            chunk_idx = int(extra.get("chunk_idx", 0) or 0)
            work_items.append((i, extra, chunk_idx))

        n_replay_contexts = len(
            {self._episode_replay_key(extra) for _, extra, _ in work_items},
        )

        def _prior_replay_count(extra: dict) -> int:
            n = len(self._normalize_prior_chunk_texts(extra))
            if self.online_student_replay_max_prior_chunks > 0:
                n = min(n, self.online_student_replay_max_prior_chunks)
            return n

        naive_llm_calls = sum(_prior_replay_count(ex) for _, ex, _ in work_items)

        replay_rows = self._run_online_replay_work(work_items, use_incremental=use_incremental)
        for batch_idx, extra, chunk_idx, result, calls, cache_hit in replay_rows:
            n_llm_calls += calls
            if cache_hit:
                n_chunk_cache_hits += 1
            n_replayed = result.n_replayed

            user_content = format_student_user_prompt(
                str(extra.get("memory_schema") or "flat"),
                retrieved_context=result.retrieved_context,
                chunk_text=str(extra.get("chunk_text") or "").strip(),
            )
            new_prompts[batch_idx] = [{"role": "user", "content": user_content}]
            extra = dict(extra)
            extra["retrieved_context"] = result.retrieved_context
            extra["online_student_replay"] = True
            extra["online_student_replay_n_prior_chunks"] = n_replayed
            extra["retrieved_memory_indices"] = result.retrieved_indices
            extra["retrieved_memory_scores"] = result.retrieved_scores
            extra["memory_bank_size_after"] = result.bank_size
            new_extras[batch_idx] = extra
            n_applied += 1
            n_replayed_total += n_replayed

        if use_incremental:
            n_llm_calls_saved = max(0, naive_llm_calls - n_llm_calls)

        batch.non_tensor_batch["raw_prompt"] = np.array(new_prompts, dtype=object)
        batch.non_tensor_batch["extra_info"] = np.array(new_extras, dtype=object)
        if "prompts" in batch.batch:
            max_prompt_len = int(batch.batch["prompts"].shape[1])
            pad_token_id = self.tokenizer.pad_token_id
            if pad_token_id is None:
                pad_token_id = self.tokenizer.eos_token_id
            chat_kwargs = dict(self.apply_chat_template_kwargs or {})
            prompt_tensors = []
            attention_tensors = []
            position_tensors = []
            for messages in new_prompts:
                ids = self.tokenizer.apply_chat_template(
                    list(messages),
                    add_generation_prompt=True,
                    tokenize=True,
                    **chat_kwargs,
                )
                ids = ids[-max_prompt_len:]
                pad_len = max_prompt_len - len(ids)
                prompt_tensors.append(
                    torch.tensor([pad_token_id] * pad_len + ids, dtype=torch.long),
                )
                attention_tensors.append(
                    torch.tensor([0] * pad_len + [1] * len(ids), dtype=torch.long),
                )
                position_tensors.append(
                    torch.tensor([0] * pad_len + list(range(len(ids))), dtype=torch.long),
                )
            device = batch.batch["prompts"].device
            batch.batch["prompts"] = torch.stack(prompt_tensors).to(device)
            batch.batch["attention_mask"] = torch.stack(attention_tensors).to(device)
            batch.batch["position_ids"] = torch.stack(position_tensors).to(device)

        # Free BGE embedder GPU memory before training step (actor/ref need the VRAM)
        self._unload_replay_embedder()

        return {
            "opsdm/online_replay_enabled": 1.0,
            "opsdm/online_replay_applied": n_applied / max(1, len(new_prompts)),
            "opsdm/online_replay_prior_chunks_mean": n_replayed_total / max(1, n_applied),
            "opsdm/online_replay_llm_calls": float(n_llm_calls),
            "opsdm/online_replay_llm_calls_saved": float(n_llm_calls_saved),
            "opsdm/online_replay_chunk_cache_hits": float(n_chunk_cache_hits),
            "opsdm/online_replay_group_by_episode": float(use_incremental),
            "opsdm/online_replay_contexts_in_batch": float(n_replay_contexts),
            "opsdm/online_replay_concurrency": float(self.online_student_replay_concurrency),
        }

    def _log_train_step_sample(
        self,
        *,
        step: int,
        extra_infos: list,
        responses: list[str],
        harness_outputs: list[Optional[dict]],
    ) -> None:
        """Print one rollout sample per step for debugging memory quality."""
        if not self.log_train_sample:
            return

        max_chars = self.log_train_sample_max_chars

        def _trunc(text: str, limit: int | None = None) -> str:
            cap = max_chars if limit is None else limit
            s = (text or "").strip()
            if cap <= 0 or len(s) <= cap:
                return s
            return s[:cap] + "\n... [truncated]"

        idx = 0
        for i, resp in enumerate(responses):
            if (resp or "").strip():
                idx = i
                break

        extra = self._normalize_extra_info(
            extra_infos[idx] if idx < len(extra_infos) else None,
        )
        response = responses[idx] if idx < len(responses) else ""
        harness = harness_outputs[idx] if idx < len(harness_outputs) else None

        meta = []
        for key in ("episode_id", "chunk_idx", "chunk_total", "context_tier", "dataset"):
            val = extra.get(key)
            if val is not None:
                meta.append(f"{key}={val}")
        if extra.get("memory_bank_size_before") is not None:
            meta.append(f"bank_before={extra.get('memory_bank_size_before')}")
        if extra.get("retrieved_memory_indices") is not None:
            meta.append(f"retrieved={extra.get('retrieved_memory_indices')}")

        if extra.get("online_student_replay_n_prior_chunks") is not None:
            meta.append(f"replay_prior={extra.get('online_student_replay_n_prior_chunks')}")
        if extra.get("online_student_replay"):
            meta.append("online_replay=1")

        lines = [
            "=" * 72,
            f"[OPSDM train step {step}] sample idx={idx}"
            + (f" ({', '.join(meta)})" if meta else ""),
            "-" * 72,
            "[student_output]",
            _trunc(response),
        ]
        retrieved = extra.get("retrieved_context")
        if retrieved:
            lines.extend(["", "[retrieved_context]", _trunc(str(retrieved), limit=min(max_chars, 5000))])
        chunk_text = extra.get("chunk_text")
        if chunk_text:
            lines.extend(["", "[chunk_excerpt]", _trunc(str(chunk_text), limit=min(max_chars, 5000))])
        if harness:
            trace = harness.get("trace") or {}
            harness_cap = min(max_chars, 5000)

            def _trace_text(node) -> str:
                if node is None:
                    return ""
                if isinstance(node, dict):
                    return str(node.get("xml") or node.get("json") or "")
                return str(node)

            # Forward = collision_scan; Backward = hypothetical_futures
            # (aligned with EXTRACTION_VERIFY_USER / GRPO_MEMORY_SCORE_USER wording).
            forward_txt = _trace_text(trace.get("collision_scan"))
            if forward_txt.strip():
                lines.extend([
                    "",
                    "[forward / collision_scan]",
                    _trunc(forward_txt, limit=harness_cap),
                ])
            backward_txt = _trace_text(trace.get("hypothetical_futures"))
            if backward_txt.strip():
                lines.extend([
                    "",
                    "[backward / hypothetical_futures]",
                    _trunc(backward_txt, limit=harness_cap),
                ])
            verify_txt = _trace_text(trace.get("extraction_verify"))
            if verify_txt.strip():
                lines.extend([
                    "",
                    "[extraction_verify]",
                    _trunc(verify_txt, limit=harness_cap),
                ])
            if harness.get("harness_xml"):
                lines.extend([
                    "",
                    "[harness_excerpt]",
                    _trunc(str(harness.get("harness_xml", "")), limit=harness_cap),
                ])

        lines.append("=" * 72)
        msg = "\n".join(lines)
        py_logger.info("\n%s", msg)
        try:
            tqdm.write(msg)
        except Exception:
            pass

    def _compute_importance_weights(self, extra_infos: list) -> torch.Tensor:
        """Weight each sample by teacher ops density (more ops → more important).

        weight_i = max(min_weight, n_ops_i / ops_norm)
        """
        weights = []
        for extra in extra_infos:
            e = self._normalize_extra_info(extra)
            n_ops = float(e.get("teacher_n_ops_applied", 0) or 0)
            w = max(self.iw_min_weight, n_ops / self.iw_ops_norm)
            weights.append(min(w, 1.0))
        return torch.tensor(weights, dtype=torch.float32)

    def _update_memory_bank(self, batch: DataProto):
        """OPSDM: retrieval is precomputed per chunk; no gold-label bank update."""
        return

    def fit(self):
        from verl.utils.tracking import Tracking
        from omegaconf import OmegaConf

        logger_track = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self._load_checkpoint()
        self.checkpoint_manager.update_weights()
        try:
            replay_export_metrics = self._prepare_replay_checkpoint_at_start()
            progress = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="OPSDM Training")

            if self.config.trainer.get("val_before_train", False) and (
                (self.mcq_val_enable and self._mcq_val_samples) or self.val_dataloader is not None
            ):
                student_m, harness_m, warm_m = self._validate()
                val_log = self._merge_val_metrics(student_m, harness_m, warm_m)
                if val_log:
                    if replay_export_metrics:
                        val_log.update(replay_export_metrics)
                    logger_track.log(data=val_log, step=self.global_steps)

            if self.config.trainer.get("val_only", False):
                progress.close()
                return

            for epoch in range(self.config.trainer.total_epochs):
                for batch_dict in self.train_dataloader:
                    if self.global_steps >= self.total_training_steps:
                        progress.close()
                        return

                    self.global_steps += 1
                    step_t0 = time.time()
                    metrics = {}

                    batch = DataProto.from_single_dict(batch_dict)
                    batch.non_tensor_batch["uid"] = np.array(
                        [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                    )

                    saved_raw_prompt = batch.non_tensor_batch.get("raw_prompt")
                    saved_extra_info = batch.non_tensor_batch.get("extra_info")

                    replay_t0 = time.time()
                    replay_metrics = self._apply_online_student_replay(batch)
                    metrics.update(replay_metrics)
                    if self.online_student_replay_enable:
                        metrics["timing/online_replay_s"] = time.time() - replay_t0
                        saved_raw_prompt = batch.non_tensor_batch.get("raw_prompt")
                        saved_extra_info = batch.non_tensor_batch.get("extra_info")

                    gen_batch = self._get_gen_batch(batch)
                    gen_batch.meta_info = {
                        "eos_token_id": self.tokenizer.eos_token_id,
                        "pad_token_id": self.tokenizer.pad_token_id,
                        "recompute_log_prob": False,
                        "do_sample": True,
                        "global_steps": self.global_steps,
                    }

                    gen_t0 = time.time()
                    gen_output = self.async_rollout_manager.generate_sequences(gen_batch)
                    metrics["timing/generate_s"] = time.time() - gen_t0

                    batch = batch.union(gen_output)
                    if saved_raw_prompt is not None and "raw_prompt" not in batch.non_tensor_batch:
                        batch.non_tensor_batch["raw_prompt"] = saved_raw_prompt
                    if saved_extra_info is not None and "extra_info" not in batch.non_tensor_batch:
                        batch.non_tensor_batch["extra_info"] = saved_extra_info

                    batch.batch["response_mask"] = compute_response_mask(batch)
                    responses = self._decode_response_texts(batch)
                    extra_infos = list(batch.non_tensor_batch.get("extra_info", []))
                    if len(extra_infos) < len(responses):
                        extra_infos = extra_infos + [None] * (len(responses) - len(extra_infos))

                    if self._aux_vllm_enable:
                        pre_harness_sleep_t0 = time.time()
                        self.checkpoint_manager.sleep_replicas()
                        self._stop_replay_vllm()
                        metrics["timing/sleep_before_aux_harness_s"] = time.time() - pre_harness_sleep_t0
                        if not self._aux_vllm_active:
                            aux_h_t0 = time.time()
                            self._start_auxiliary_vllm()
                            metrics["timing/aux_vllm_start_s"] = time.time() - aux_h_t0
                        metrics["opsdm/aux_vllm_active"] = 1.0

                    harness_t0 = time.time()
                    harness_outputs = self._run_opsdm_harness_batch(extra_infos, responses)
                    metrics["timing/harness_s"] = time.time() - harness_t0
                    metrics["opsdm/harness_ok"] = sum(1 for h in harness_outputs if h) / max(1, len(harness_outputs))

                    if self._aux_vllm_enable:
                        aux_h_stop_t0 = time.time()
                        self._stop_auxiliary_vllm(wait_gpu_clear=True)
                        metrics["timing/aux_vllm_stop_before_update_s"] = time.time() - aux_h_stop_t0
                        metrics["opsdm/aux_vllm_active"] = 0.0

                    self._log_train_step_sample(
                        step=self.global_steps,
                        extra_infos=extra_infos,
                        responses=responses,
                        harness_outputs=harness_outputs,
                    )

                    sleep_t0 = time.time()
                    self.checkpoint_manager.sleep_replicas()
                    metrics["timing/sleep_s"] = time.time() - sleep_t0

                    # Importance weighting: higher weight for chunks with more teacher ops
                    sample_weights = None
                    if self.iw_enable:
                        sample_weights = self._compute_importance_weights(extra_infos)
                        metrics["opsdm/iw_mean"] = float(sample_weights.mean().item())
                        metrics["opsdm/iw_min"] = float(sample_weights.min().item())
                        metrics["opsdm/iw_max"] = float(sample_weights.max().item())

                    build_t0 = time.time()
                    opsdm_cfg = self.config.get("opsdm", {})
                    opsdm_batch = build_opsdm_batch_from_verl_batch(
                        batch=batch,
                        tokenizer=self.tokenizer,
                        max_length=self.opsd_max_length,
                        harness_outputs=harness_outputs,
                        apply_chat_template_kwargs=self.apply_chat_template_kwargs,
                        teacher_apply_chat_template_kwargs=self.teacher_apply_chat_template_kwargs,
                        mask_memory_operations_only=self.mask_memory_operations_only,
                        max_response_kl_tokens=opsdm_cfg.get("max_response_kl_tokens"),
                        sample_weights=sample_weights,
                        dpo_enabled=self.dpo_enable,
                    )
                    metrics["timing/build_batch_s"] = time.time() - build_t0

                    fsdp_t0 = time.time()
                    if opsdm_batch is not None:
                        opsdm_batch = self._pad_opsd_batch_for_dispatch(opsdm_batch)
                        opsdm_batch.meta_info["opsd_loss_type"] = self.loss_type
                        opsdm_batch.meta_info["opsd_beta"] = self.beta
                        opsdm_batch.meta_info["opsd_chunk_size"] = self.chunk_size
                        opsdm_batch.meta_info["opsd_sample_ratio"] = self.sample_ratio
                        opsdm_batch.meta_info["opsd_entropy_alpha"] = self.entropy_alpha
                        opsdm_batch.meta_info["opsd_jsd_gamma"] = self.jsd_gamma
                        opsdm_batch.meta_info["opsd_jsd_topk"] = self.jsd_topk
                        if self.kl_clip_tau is not None:
                            opsdm_batch.meta_info["opsd_kl_clip_tau"] = self.kl_clip_tau
                        opsdm_batch.meta_info["opsd_iewd_enable"] = self.iewd_enable
                        opsdm_batch.meta_info["opsd_iewd_beta"] = self.iewd_beta
                        opsdm_batch.meta_info["opsd_iewd_gamma"] = self.iewd_gamma
                        opsdm_batch.meta_info["opsd_iewd_weight_floor"] = self.iewd_weight_floor
                        if self.iewd_weight_cap is not None:
                            opsdm_batch.meta_info["opsd_iewd_weight_cap"] = self.iewd_weight_cap
                        opsdm_batch.meta_info["opsd_iewd_weight_normalize"] = self.iewd_weight_normalize
                        opsdm_batch.meta_info["opsd_dpo_enable"] = self.dpo_enable
                        opsdm_batch.meta_info["opsd_dpo_beta"] = self.dpo_beta
                        opsdm_batch.meta_info["opsd_dpo_loss_weight"] = self.dpo_loss_weight
                        opsdm_batch.meta_info["opsd_dpo_kl_weight"] = self.dpo_kl_weight
                        if self.ema_teacher_enable:
                            opsdm_batch.meta_info["opsd_ema_alpha"] = self.ema_teacher_alpha

                        out = self.actor_rollout_wg.update_opsd(opsdm_batch)
                        metrics.update(reduce_metrics(out.meta_info["metrics"]))
                    else:
                        metrics["opsdm/skipped"] = 1.0
                    metrics["timing/fsdp_update_s"] = time.time() - fsdp_t0

                    wake_t0 = time.time()
                    self.checkpoint_manager.update_weights()
                    metrics["timing/update_weights_s"] = time.time() - wake_t0
                    metrics.update(self._export_replay_checkpoint())
                    metrics["timing/step_s"] = time.time() - step_t0
                    metrics["training/global_step"] = self.global_steps
                    metrics["training/epoch"] = epoch
                    logger_track.log(data=metrics, step=self.global_steps)
                    progress.update(1)

                    is_last = self.global_steps >= self.total_training_steps
                    if self.test_freq > 0 and self.global_steps % self.test_freq == 0:
                        student_m, harness_m, warm_m = self._validate()
                        val_log = self._merge_val_metrics(student_m, harness_m, warm_m)
                        if val_log:
                            logger_track.log(data=val_log, step=self.global_steps)

                    save_freq = self.config.trainer.save_freq
                    if save_freq > 0 and (is_last or self.global_steps % save_freq == 0):
                        self._save_checkpoint()

                    if is_last:
                        progress.close()
                        py_logger.info("OPSDM training complete at step %d", self.global_steps)
                        return

            progress.close()
        finally:
            self._stop_auxiliary_vllm()
            self._stop_replay_vllm()
