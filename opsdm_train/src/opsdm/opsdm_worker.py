"""
OPSD Worker: extends verl's ActorRolloutRefWorker with divergence-based training.

The same model p_theta serves as both:
  - Teacher p_T(·|x, y*): conditioned on question + ground truth answer
  - Student p_S(·|x): conditioned on question only

Training step:
  1. Forward teacher (ref model) on teacher_input_ids (prompt includes y*) -> teacher logits
  2. Forward student (actor model) on student_input_ids (prompt is x only) -> student logits
  3. Compute token-wise divergence along student rollout positions
  4. Backward and step optimizer
"""

import logging

import torch
import torch.nn.functional as F
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from verl.protocol import DataProto
from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.utils.attention_utils import index_first_axis, rearrange, unpad_input
from verl.utils.device import get_device_id
from verl.utils.fsdp_utils import (
    load_fsdp_model_to_gpu,
    load_fsdp_optimizer,
    offload_fsdp_model_to_cpu,
    offload_fsdp_optimizer,
)
from verl.utils.torch_functional import entropy_from_logits_with_chunking
from verl.utils.ulysses import gather_outputs_and_unpad, ulysses_pad_and_slice_inputs
from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker

from .losses import (
    LOSS_FN_MAP,
    compute_inverse_mile_weights,
    compute_teacher_token_stats,
    entropy_weighted_sample,
    inverse_mile_weight_metrics,
)

logger = logging.getLogger(__name__)


def _compute_opsd_divergence_loss(
    loss_fn,
    loss_type: str,
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    *,
    beta: float,
    chunk_size: int,
    kl_clip_tau: float | None,
    token_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int, dict]:
    """Run forward/reverse KL or JSD; optional per-token cap at kl_clip_tau."""
    kwargs = {"chunk_size": chunk_size, "kl_clip_tau": kl_clip_tau}
    if token_weights is not None and loss_type == "forward_kl":
        kwargs["token_weights"] = token_weights
    if loss_type == "jsd":
        return loss_fn(teacher_logits, student_logits, beta=beta, **kwargs)
    return loss_fn(teacher_logits, student_logits, **kwargs)


def _shift_loss_mask_right_per_sequence(loss_mask_rmpad: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Shift loss-mask labels within each unpadded sequence only.

    The padded path uses ``loss_mask[:, 1:]`` so each logit at position ``t``
    is trained against whether token ``t + 1`` belongs to the response. After
    unpadding, we must preserve that same next-token alignment without letting
    the final token of one sample spill into the first token of the next.
    """
    shifted = torch.zeros_like(loss_mask_rmpad)
    for seq_start, seq_end in zip(cu_seqlens[:-1], cu_seqlens[1:], strict=True):
        start = int(seq_start.item())
        end = int(seq_end.item())
        if end - start > 1:
            shifted[start : end - 1] = loss_mask_rmpad[start + 1 : end]
    return shifted


def _shift_ids_within_sequences(ids_rmpad: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Get next-token target IDs within each unpadded sequence.

    For each sequence, target[t] = ids[t+1]. The last token of each sequence
    gets 0 (won't be selected by loss_mask anyway).
    """
    shifted = torch.zeros_like(ids_rmpad)
    for seq_start, seq_end in zip(cu_seqlens[:-1], cu_seqlens[1:], strict=True):
        s, e = int(seq_start.item()), int(seq_end.item())
        if e - s > 1:
            shifted[s : e - 1] = ids_rmpad[s + 1 : e]
    return shifted


class OPSDMWorker(AsyncActorRolloutRefWorker):
    """Worker with OPSD divergence training on top of verl's actor+rollout+ref.

    Inherits actor_module_fsdp (student) and ref_module_fsdp (teacher) from
    the HybridEngine ActorRolloutRef worker.
    """

    def __init__(self, config, role: str, **kwargs):
        # The parent trainer's init_workers() creates hybrid-engine workers with
        # role="actor_rollout", which sets _is_ref=False and skips building
        # ref_module_fsdp.  OPSD needs the colocated ref model as the teacher,
        # so we promote the role to "actor_rollout_ref".
        if role == "actor_rollout":
            role = "actor_rollout_ref"
        super().__init__(config=config, role=role, **kwargs)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def export_hf_replay_checkpoint(self, local_path: str, global_step: int = 0) -> dict:
        """Export actor FSDP weights to HuggingFace for external replay vLLM."""
        assert self._is_actor, "export_hf_replay_checkpoint requires actor role"

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        from opsdm.replay_checkpoint_export import export_fsdp_actor_to_hf

        processing_class = self.processor if self.processor is not None else self.tokenizer
        export_fsdp_actor_to_hf(
            self.actor_module_fsdp,
            processing_class,
            local_path,
            global_step=global_step,
        )

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)

        return {"replay_export_path": local_path, "replay_export_step": int(global_step)}

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def update_opsd(self, data: DataProto) -> DataProto:
        """One OPSD training step: divergence between teacher and student.

        Uses a two-phase approach to avoid holding both models on GPU simultaneously:
          Phase 1: Load teacher (ref) → run all teacher forwards → cache logits on CPU → offload teacher
          Phase 2: Load student (actor) + optimizer → train with cached teacher logits → offload

        Input DataProto batch keys:
          teacher_input_ids, teacher_attention_mask, teacher_position_ids, teacher_loss_mask
          student_input_ids, student_attention_mask, student_position_ids, student_loss_mask

        Meta info:
          opsd_loss_type: "reverse_kl" | "forward_kl" | "jsd"
          opsd_beta: JSD interpolation (only used for jsd)
          opsd_chunk_size: tokens per chunk for loss computation
        """
        assert self._is_actor, "update_opsd requires actor role"

        def _mem(tag):
            alloc = torch.cuda.memory_allocated() / (1024**3)
            reserved = torch.cuda.memory_reserved() / (1024**3)
            logger.info("[OPSD-MEM] %s: allocated=%.2f GB, reserved=%.2f GB", tag, alloc, reserved)

        ref_needs_offload = self.config.ref.fsdp_config.get("param_offload", False)

        data = data.to("cpu")
        loss_type = data.meta_info.get("opsd_loss_type", "reverse_kl")
        beta = data.meta_info.get("opsd_beta", 0.5)
        chunk_size = data.meta_info.get("opsd_chunk_size", 512)
        sample_ratio = data.meta_info.get("opsd_sample_ratio", 1.0)
        entropy_alpha = data.meta_info.get("opsd_entropy_alpha", 2.0)
        jsd_gamma = data.meta_info.get("opsd_jsd_gamma", 0.0)
        jsd_topk = data.meta_info.get("opsd_jsd_topk", 0)
        kl_clip_tau = data.meta_info.get("opsd_kl_clip_tau")
        if kl_clip_tau is not None and float(kl_clip_tau) <= 0:
            kl_clip_tau = None
        iewd_enable = bool(data.meta_info.get("opsd_iewd_enable", False))
        iewd_beta = float(data.meta_info.get("opsd_iewd_beta", 1.0))
        iewd_gamma = float(data.meta_info.get("opsd_iewd_gamma", 1.0))
        iewd_weight_floor = float(data.meta_info.get("opsd_iewd_weight_floor", 0.0))
        iewd_weight_cap = data.meta_info.get("opsd_iewd_weight_cap")
        iewd_weight_cap = float(iewd_weight_cap) if iewd_weight_cap is not None else None
        iewd_weight_normalize = bool(data.meta_info.get("opsd_iewd_weight_normalize", True))
        dpo_enable = bool(data.meta_info.get("opsd_dpo_enable", False))
        dpo_beta = float(data.meta_info.get("opsd_dpo_beta", 0.1))
        dpo_loss_weight = float(data.meta_info.get("opsd_dpo_loss_weight", 1.0))
        dpo_kl_weight = float(data.meta_info.get("opsd_dpo_kl_weight", 1.0))
        dpo_enable = dpo_enable and "dpo_ref_chosen_input_ids" in data.batch

        use_remove_padding = self.config.model.get("use_remove_padding", False)
        micro_batch_size = self.config.actor.get(
            "ppo_micro_batch_size_per_gpu",
            self.config.actor.get("micro_batch_size_per_gpu", 2),
        )
        device = get_device_id()

        batch_size = data.batch["student_input_ids"].shape[0]
        if batch_size == 0:
            return DataProto(meta_info={"metrics": {"opsd/loss": 0.0, "opsd/num_tokens": 0}})

        micro_batches = list(data.split(micro_batch_size))
        logger.info("[OPSD-MEM] batch_size=%d, micro_batches=%d, micro_batch_size=%d, ref_needs_offload=%s",
                     batch_size, len(micro_batches), micro_batch_size, ref_needs_offload)
        _mem("before-ulysses")

        with self.ulysses_sharding_manager:
            # ------------------------------------------------------------------
            # Phase 1: Teacher forward — only ref model on GPU
            # ------------------------------------------------------------------
            _mem("phase1-before-ref-load")
            if hasattr(self, "ref_module_fsdp") and self.ref_module_fsdp is not None and ref_needs_offload:
                load_fsdp_model_to_gpu(self.ref_module_fsdp)
            _mem("phase1-after-ref-load")

            self.ref_module_fsdp.eval()
            forward_fn = self._forward_logits_unpadded if use_remove_padding else self._forward_logits_padded
            logprob_fn = (
                self._sequence_logprobs_unpadded
                if use_remove_padding else self._sequence_logprobs_padded
            )
            teacher_logits_cache = []  # list of (teacher_logits_cpu, is_valid)
            dpo_ref_cache = []  # list of (ref_w_logp_cpu, ref_l_logp_cpu, is_valid)

            for i, micro_batch in enumerate(micro_batches):
                micro_batch = micro_batch.to(device)
                valid_row_mask = micro_batch.batch.get("valid_row_mask")
                if valid_row_mask is not None:
                    valid_row_mask = valid_row_mask.bool()
                    if not valid_row_mask.any():
                        teacher_logits_cache.append((None, False))
                        dpo_ref_cache.append((None, None, False))
                        continue

                t_input_ids = micro_batch.batch["teacher_input_ids"]
                t_attention_mask = micro_batch.batch["teacher_attention_mask"]
                t_position_ids = micro_batch.batch["teacher_position_ids"]
                t_loss_mask = micro_batch.batch["teacher_loss_mask"]

                if valid_row_mask is not None:
                    t_input_ids = t_input_ids[valid_row_mask]
                    t_attention_mask = t_attention_mask[valid_row_mask]
                    t_position_ids = t_position_ids[valid_row_mask]
                    t_loss_mask = t_loss_mask[valid_row_mask]

                logger.info("[OPSD-MEM] phase1 micro_batch[%d]: teacher_ids shape=%s, loss_mask response_tokens=%d",
                            i, list(t_input_ids.shape), int(t_loss_mask[:, 1:].sum().item()))
                _mem(f"phase1-mb{i}-before-teacher-fwd")

                with torch.no_grad():
                    teacher_logits = forward_fn(
                        self.ref_module_fsdp, t_input_ids, t_attention_mask, t_position_ids, t_loss_mask
                    )
                logger.info("[OPSD-MEM] phase1 micro_batch[%d]: teacher_logits shape=%s",
                            i, list(teacher_logits.shape))
                _mem(f"phase1-mb{i}-after-teacher-fwd")

                teacher_logits_cache.append((teacher_logits.to("cpu"), True))
                del teacher_logits
                _mem(f"phase1-mb{i}-after-cache-to-cpu")

                if dpo_enable:
                    rw_input_ids = micro_batch.batch["dpo_ref_chosen_input_ids"]
                    rw_attention_mask = micro_batch.batch["dpo_ref_chosen_attention_mask"]
                    rw_position_ids = micro_batch.batch["dpo_ref_chosen_position_ids"]
                    rw_loss_mask = micro_batch.batch["dpo_ref_chosen_loss_mask"]
                    rl_input_ids = micro_batch.batch["dpo_ref_rejected_input_ids"]
                    rl_attention_mask = micro_batch.batch["dpo_ref_rejected_attention_mask"]
                    rl_position_ids = micro_batch.batch["dpo_ref_rejected_position_ids"]
                    rl_loss_mask = micro_batch.batch["dpo_ref_rejected_loss_mask"]
                    if valid_row_mask is not None:
                        rw_input_ids = rw_input_ids[valid_row_mask]
                        rw_attention_mask = rw_attention_mask[valid_row_mask]
                        rw_position_ids = rw_position_ids[valid_row_mask]
                        rw_loss_mask = rw_loss_mask[valid_row_mask]
                        rl_input_ids = rl_input_ids[valid_row_mask]
                        rl_attention_mask = rl_attention_mask[valid_row_mask]
                        rl_position_ids = rl_position_ids[valid_row_mask]
                        rl_loss_mask = rl_loss_mask[valid_row_mask]
                    with torch.no_grad():
                        ref_w_logp, _ = logprob_fn(
                            self.ref_module_fsdp,
                            rw_input_ids,
                            rw_attention_mask,
                            rw_position_ids,
                            rw_loss_mask,
                            chunk_size=chunk_size,
                        )
                        ref_l_logp, _ = logprob_fn(
                            self.ref_module_fsdp,
                            rl_input_ids,
                            rl_attention_mask,
                            rl_position_ids,
                            rl_loss_mask,
                            chunk_size=chunk_size,
                        )
                    dpo_ref_cache.append((ref_w_logp.to("cpu"), ref_l_logp.to("cpu"), True))
                else:
                    dpo_ref_cache.append((None, None, False))

            _mem("phase1-before-ref-offload")
            if ref_needs_offload:
                offload_fsdp_model_to_cpu(self.ref_module_fsdp)
            _mem("phase1-after-ref-offload")

            torch.cuda.empty_cache()
            _mem("phase1-after-empty-cache")

            # ------------------------------------------------------------------
            # Phase 2: Student forward + loss + backward — actor + optimizer on GPU
            # ------------------------------------------------------------------
            if self._is_offload_param:
                load_fsdp_model_to_gpu(self.actor_module_fsdp)
            _mem("phase2-after-actor-load")
            if self._is_offload_optimizer:
                load_fsdp_optimizer(optimizer=self.actor_optimizer, device_id=device)
            _mem("phase2-after-optimizer-load")

            use_sample_weights = "sample_weights" in data.batch
            metrics = self._opsd_training_step(
                micro_batches, teacher_logits_cache,
                loss_type=loss_type, beta=beta, chunk_size=chunk_size,
                use_remove_padding=use_remove_padding, device=device, batch_size=batch_size,
                use_sample_weights=use_sample_weights,
                sample_ratio=sample_ratio, entropy_alpha=entropy_alpha,
                jsd_gamma=jsd_gamma, jsd_topk=jsd_topk,
                kl_clip_tau=kl_clip_tau,
                iewd_enable=iewd_enable,
                iewd_beta=iewd_beta,
                iewd_gamma=iewd_gamma,
                iewd_weight_floor=iewd_weight_floor,
                iewd_weight_cap=iewd_weight_cap,
                iewd_weight_normalize=iewd_weight_normalize,
                dpo_ref_cache=dpo_ref_cache,
                dpo_enable=dpo_enable,
                dpo_beta=dpo_beta,
                dpo_loss_weight=dpo_loss_weight,
                dpo_kl_weight=dpo_kl_weight,
            )

            lr = self.actor_lr_scheduler.get_last_lr()[0]
            metrics["opsd/lr"] = lr.item() if torch.is_tensor(lr) else lr
            if metrics["opsd/num_tokens"] > 0:
                self.actor_lr_scheduler.step()
            else:
                metrics["opsd/skipped_step"] = 1.0

            metrics["perf/max_memory_allocated_gb"] = torch.cuda.max_memory_allocated() / (1024**3)

            # EMA teacher: blend student weights into ref after optimizer step
            ema_alpha = data.meta_info.get("opsd_ema_alpha")
            if ema_alpha is not None and 0 < float(ema_alpha) < 1:
                self._ema_update_ref(float(ema_alpha))
                metrics["opsd/ema_alpha"] = float(ema_alpha)

            output = DataProto(meta_info={"metrics": metrics})
            output = output.to("cpu")

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.actor_optimizer)

        return output

    @torch.no_grad()
    def _ema_update_ref(self, alpha: float) -> None:
        """θ_ref ← α·θ_ref + (1−α)·θ_actor.

        FSDP param_offload may leave actor/ref shards on different devices
        after optimizer step, so we align per-parameter before blending.
        """
        for p_ref, p_actor in zip(
            self.ref_module_fsdp.parameters(),
            self.actor_module_fsdp.parameters(),
            strict=True,
        ):
            actor_data = p_actor.data
            if actor_data.device != p_ref.data.device:
                actor_data = actor_data.to(p_ref.data.device)
            p_ref.data.mul_(alpha).add_(actor_data, alpha=1.0 - alpha)

    def _opsd_training_step(
        self,
        micro_batches: list,
        teacher_logits_cache: list,
        loss_type: str = "reverse_kl",
        beta: float = 0.5,
        chunk_size: int = 512,
        use_remove_padding: bool = False,
        device: int = 0,
        batch_size: int = 0,
        use_sample_weights: bool = False,
        sample_ratio: float = 1.0,
        entropy_alpha: float = 2.0,
        jsd_gamma: float = 0.0,
        jsd_topk: int = 0,
        kl_clip_tau: float | None = None,
        iewd_enable: bool = False,
        iewd_beta: float = 1.0,
        iewd_gamma: float = 1.0,
        iewd_weight_floor: float = 0.0,
        iewd_weight_cap: float | None = None,
        iewd_weight_normalize: bool = True,
        dpo_ref_cache: list | None = None,
        dpo_enable: bool = False,
        dpo_beta: float = 0.1,
        dpo_loss_weight: float = 1.0,
        dpo_kl_weight: float = 1.0,
    ) -> dict:
        """Core OPSD training with pre-computed teacher logits.

        Teacher logits are already cached on CPU from phase 1. This phase only
        has the student (actor) model + optimizer on GPU, avoiding OOM from
        holding both models simultaneously.

        For each micro-batch:
          1. Move cached teacher logits to GPU
          2. Student forward (trainable actor) on student_input_ids -> logits
          3. Compute divergence loss (chunk-wise for memory efficiency)
          4. Backward with gradient accumulation scaling
        """
        self.actor_module_fsdp.train()

        active_micro_batches = sum(1 for _, is_valid in teacher_logits_cache if is_valid)
        grad_accum = max(1, active_micro_batches)

        loss_fn = LOSS_FN_MAP[loss_type]
        forward_fn = self._forward_logits_unpadded if use_remove_padding else self._forward_logits_padded
        logprob_fn = (
            self._sequence_logprobs_unpadded
            if use_remove_padding else self._sequence_logprobs_padded
        )

        self.actor_optimizer.zero_grad()
        total_loss = 0.0
        total_entropy_sum = 0.0
        total_tokens = 0
        total_rows = 0
        total_sampled_tokens = 0
        kl_clip_metrics: dict = {}
        iewd_metrics: dict = {}
        total_kl_recovery_loss = 0.0
        total_dpo_loss = 0.0
        total_dpo_margin = 0.0
        total_dpo_tokens_w = 0
        total_dpo_tokens_l = 0
        n_dpo_batches = 0

        def _mem2(tag):
            alloc = torch.cuda.memory_allocated() / (1024**3)
            reserved = torch.cuda.memory_reserved() / (1024**3)
            logger.info("[OPSD-MEM] %s: allocated=%.2f GB, reserved=%.2f GB", tag, alloc, reserved)

        if dpo_ref_cache is None:
            dpo_ref_cache = [(None, None, False)] * len(micro_batches)

        for i, (micro_batch, (cached_teacher_logits, is_valid), dpo_ref_info) in enumerate(
            zip(micro_batches, teacher_logits_cache, dpo_ref_cache, strict=True)
        ):
            if not is_valid:
                continue

            micro_batch = micro_batch.to(device)

            valid_row_mask = micro_batch.batch.get("valid_row_mask")
            if valid_row_mask is not None:
                valid_row_mask = valid_row_mask.bool()

            s_input_ids = micro_batch.batch["student_input_ids"]
            s_attention_mask = micro_batch.batch["student_attention_mask"]
            s_position_ids = micro_batch.batch["student_position_ids"]
            s_loss_mask = micro_batch.batch["student_loss_mask"]

            if valid_row_mask is not None:
                s_input_ids = s_input_ids[valid_row_mask]
                s_attention_mask = s_attention_mask[valid_row_mask]
                s_position_ids = s_position_ids[valid_row_mask]
                s_loss_mask = s_loss_mask[valid_row_mask]

            _mem2(f"phase2-mb{i}-before-teacher-to-gpu")
            teacher_logits = cached_teacher_logits.to(device)
            logger.info("[OPSD-MEM] phase2 micro_batch[%d]: student_ids shape=%s, cached_teacher shape=%s",
                        i, list(s_input_ids.shape), list(teacher_logits.shape))
            _mem2(f"phase2-mb{i}-after-teacher-to-gpu")

            student_logits = forward_fn(
                self.actor_module_fsdp, s_input_ids, s_attention_mask, s_position_ids, s_loss_mask
            )
            logger.info("[OPSD-MEM] phase2 micro_batch[%d]: student_logits shape=%s", i, list(student_logits.shape))
            _mem2(f"phase2-mb{i}-after-student-fwd")

            if teacher_logits.shape[0] != student_logits.shape[0]:
                raise RuntimeError(
                    "Teacher and student response token counts diverged. "
                    "This usually means prompt truncation dropped response tokens."
                )
            if teacher_logits.shape[0] == 0:
                del teacher_logits
                continue

            _mem2(f"phase2-mb{i}-before-loss")

            if use_remove_padding:
                target_ids = self._extract_response_target_ids_unpadded(
                    s_input_ids, s_attention_mask, s_loss_mask,
                )
            else:
                target_ids = self._extract_response_target_ids_padded(s_input_ids, s_loss_mask)

            # Entropy-weighted token sampling: focus loss on high-entropy / high-KL tokens.
            # sample_ratio=1.0 disables sampling (all tokens used).
            sample_info = {}
            if sample_ratio < 1.0:
                student_logits, teacher_logits, sample_info = entropy_weighted_sample(
                    student_logits, teacher_logits,
                    sample_ratio=sample_ratio,
                    entropy_alpha=entropy_alpha,
                    jsd_gamma=jsd_gamma,
                    jsd_topk=jsd_topk,
                    chunk_size=chunk_size,
                )
                if sample_info and target_ids.numel() == sample_info["n_total"]:
                    target_ids = target_ids[sample_info["sampled_indices"].to(target_ids.device)]
            total_sampled_tokens += student_logits.shape[0]

            token_weights = None
            if (
                iewd_enable
                and loss_type == "forward_kl"
                and teacher_logits.shape[0] > 0
                and target_ids.shape[0] == teacher_logits.shape[0]
            ):
                with torch.no_grad():
                    t_norm_ent, t_token_prob = compute_teacher_token_stats(
                        teacher_logits, target_ids, chunk_size=chunk_size,
                    )
                    token_weights = compute_inverse_mile_weights(
                        t_norm_ent,
                        t_token_prob,
                        beta=iewd_beta,
                        gamma=iewd_gamma,
                        weight_floor=iewd_weight_floor,
                        weight_cap=iewd_weight_cap,
                        weight_normalize=iewd_weight_normalize,
                    )
                    for k, v in inverse_mile_weight_metrics(token_weights).items():
                        iewd_metrics[k] = iewd_metrics.get(k, 0.0) + v
                    iewd_metrics["opsd/iewd_teacher_entropy_mean"] = (
                        iewd_metrics.get("opsd/iewd_teacher_entropy_mean", 0.0)
                        + float(t_norm_ent.mean().item())
                    )
                    iewd_metrics["opsd/iewd_teacher_disagreement_mean"] = (
                        iewd_metrics.get("opsd/iewd_teacher_disagreement_mean", 0.0)
                        + float((1.0 - t_token_prob).mean().item())
                    )
                    iewd_metrics["_iewd_batches"] = iewd_metrics.get("_iewd_batches", 0) + 1

            # Per-sample reward weighting: compute loss per sample, weight, then average
            mb_sample_weights = None
            if use_sample_weights and "sample_weights" in micro_batch.batch:
                mb_sample_weights = micro_batch.batch["sample_weights"]
                if valid_row_mask is not None:
                    mb_sample_weights = mb_sample_weights[valid_row_mask]
                mb_sample_weights = mb_sample_weights.to(device)

            if mb_sample_weights is not None:
                # Compute per-sample loss using loss_mask to identify sample boundaries
                # s_loss_mask: (n_valid_rows, seq_len), teacher/student_logits: (N_response_tokens, V)
                # We need to map response tokens back to samples
                per_sample_token_counts = s_loss_mask[:, 1:].sum(dim=1).long()  # tokens per sample
                sample_losses = []
                token_offset = 0
                for si in range(per_sample_token_counts.shape[0]):
                    n_tok = per_sample_token_counts[si].item()
                    if n_tok == 0:
                        sample_losses.append(torch.tensor(0.0, device=device))
                        continue
                    t_slice = teacher_logits[token_offset:token_offset + n_tok]
                    s_slice = student_logits[token_offset:token_offset + n_tok]
                    w_slice = (
                        token_weights[token_offset:token_offset + n_tok]
                        if token_weights is not None else None
                    )
                    sl, _, km = _compute_opsd_divergence_loss(
                        loss_fn, loss_type, t_slice, s_slice,
                        beta=beta, chunk_size=chunk_size, kl_clip_tau=kl_clip_tau,
                        token_weights=w_slice,
                    )
                    kl_clip_metrics.update(km)
                    sample_losses.append(sl)
                    token_offset += n_tok
                sample_losses = torch.stack(sample_losses)
                loss = (sample_losses * mb_sample_weights).sum() / mb_sample_weights.sum()
                n_tokens = int(per_sample_token_counts.sum().item())
            else:
                loss, n_tokens, km = _compute_opsd_divergence_loss(
                    loss_fn, loss_type, teacher_logits, student_logits,
                    beta=beta, chunk_size=chunk_size, kl_clip_tau=kl_clip_tau,
                    token_weights=token_weights,
                )
                kl_clip_metrics.update(km)
            kl_recovery_loss = loss
            kl_recovery_loss_item = float(kl_recovery_loss.detach().item())
            total_kl_recovery_loss += kl_recovery_loss_item
            loss_metric_value = kl_recovery_loss_item

            # Entropy only needs the OPSD student logits. Do it before any early
            # backward/delete so DPO forwards do not overlap with this graph.
            with torch.no_grad():
                token_entropy = entropy_from_logits_with_chunking(student_logits, chunk_size=chunk_size)
                total_entropy_sum += token_entropy.sum().item()

            did_backward = False

            if dpo_enable and dpo_ref_info[2]:
                scaled_kl = (dpo_kl_weight * kl_recovery_loss) / grad_accum
                scaled_kl.backward()
                did_backward = True

                del teacher_logits, student_logits, kl_recovery_loss, loss, scaled_kl
                if token_weights is not None:
                    del token_weights
                torch.cuda.empty_cache()
                _mem2(f"phase2-mb{i}-after-kl-backward-before-dpo")

                sw_input_ids = micro_batch.batch["dpo_student_chosen_input_ids"]
                sw_attention_mask = micro_batch.batch["dpo_student_chosen_attention_mask"]
                sw_position_ids = micro_batch.batch["dpo_student_chosen_position_ids"]
                sw_loss_mask = micro_batch.batch["dpo_student_chosen_loss_mask"]
                sl_input_ids = micro_batch.batch["dpo_student_rejected_input_ids"]
                sl_attention_mask = micro_batch.batch["dpo_student_rejected_attention_mask"]
                sl_position_ids = micro_batch.batch["dpo_student_rejected_position_ids"]
                sl_loss_mask = micro_batch.batch["dpo_student_rejected_loss_mask"]
                if valid_row_mask is not None:
                    sw_input_ids = sw_input_ids[valid_row_mask]
                    sw_attention_mask = sw_attention_mask[valid_row_mask]
                    sw_position_ids = sw_position_ids[valid_row_mask]
                    sw_loss_mask = sw_loss_mask[valid_row_mask]
                    sl_input_ids = sl_input_ids[valid_row_mask]
                    sl_attention_mask = sl_attention_mask[valid_row_mask]
                    sl_position_ids = sl_position_ids[valid_row_mask]
                    sl_loss_mask = sl_loss_mask[valid_row_mask]

                ref_w_logp = dpo_ref_info[0].to(device)
                ref_l_logp = dpo_ref_info[1].to(device)

                # Memory-efficient DPO VJP:
                # 1) no_grad forwards compute exact scalar coefficients dL/dlogp.
                # 2) recompute chosen and rejected one at a time with grad, then
                #    backward with those coefficients. This is equivalent to
                #    backward(dpo_loss) but never keeps both DPO graphs alive.
                with torch.no_grad():
                    student_w_value, student_w_counts = logprob_fn(
                        self.actor_module_fsdp,
                        sw_input_ids,
                        sw_attention_mask,
                        sw_position_ids,
                        sw_loss_mask,
                        chunk_size=chunk_size,
                    )
                    student_l_value, student_l_counts = logprob_fn(
                        self.actor_module_fsdp,
                        sl_input_ids,
                        sl_attention_mask,
                        sl_position_ids,
                        sl_loss_mask,
                        chunk_size=chunk_size,
                    )
                    dpo_margin = dpo_beta * (
                        (student_w_value - ref_w_logp) - (student_l_value - ref_l_logp)
                    )
                    dpo_losses = -F.logsigmoid(dpo_margin)
                    if mb_sample_weights is not None:
                        denom = mb_sample_weights.sum().clamp_min(1e-8)
                        sample_coeff = mb_sample_weights / denom
                        dpo_loss_value = (dpo_losses * sample_coeff).sum()
                    else:
                        sample_coeff = torch.full_like(
                            dpo_losses,
                            1.0 / max(1, dpo_losses.numel()),
                        )
                        dpo_loss_value = (dpo_losses * sample_coeff).sum()

                    # d[-log sigmoid(m)]/dm = sigmoid(m) - 1.
                    grad_margin = (torch.sigmoid(dpo_margin) - 1.0) * sample_coeff
                    grad_w = (dpo_loss_weight * dpo_beta * grad_margin / grad_accum).detach()
                    grad_l = (-dpo_loss_weight * dpo_beta * grad_margin / grad_accum).detach()
                    dpo_loss_item = float(dpo_loss_value.item())
                    dpo_margin_item = float(dpo_margin.mean().item())

                loss_metric_value = dpo_loss_weight * dpo_loss_item + dpo_kl_weight * kl_recovery_loss_item
                total_dpo_loss += dpo_loss_item
                total_dpo_margin += dpo_margin_item
                total_dpo_tokens_w += int(student_w_counts.sum().item())
                total_dpo_tokens_l += int(student_l_counts.sum().item())
                n_dpo_batches += 1

                del student_w_value, student_l_value, dpo_margin, dpo_losses, dpo_loss_value
                torch.cuda.empty_cache()

                student_w_logp, _ = logprob_fn(
                    self.actor_module_fsdp,
                    sw_input_ids,
                    sw_attention_mask,
                    sw_position_ids,
                    sw_loss_mask,
                    chunk_size=chunk_size,
                )
                student_w_logp.backward(grad_w)
                del student_w_logp, grad_w
                torch.cuda.empty_cache()
                _mem2(f"phase2-mb{i}-after-dpo-chosen-backward")

                student_l_logp, _ = logprob_fn(
                    self.actor_module_fsdp,
                    sl_input_ids,
                    sl_attention_mask,
                    sl_position_ids,
                    sl_loss_mask,
                    chunk_size=chunk_size,
                )
                student_l_logp.backward(grad_l)
                del (
                    student_l_logp, grad_l, ref_w_logp, ref_l_logp,
                    student_w_counts, student_l_counts,
                )
            else:
                del teacher_logits
                if token_weights is not None:
                    del token_weights
                _mem2(f"phase2-mb{i}-after-loss-del-teacher")

            if not did_backward:
                scaled_loss = loss / grad_accum
                scaled_loss.backward()
                del scaled_loss
            _mem2(f"phase2-mb{i}-after-backward")

            total_loss += loss_metric_value
            total_tokens += n_tokens
            total_rows += s_input_ids.shape[0]
            if not did_backward:
                del loss

        if total_tokens == 0:
            self.actor_optimizer.zero_grad()
            return {
                "opsd/loss": 0.0,
                "opsd/entropy": 0.0,
                "opsd/grad_norm": 0.0,
                "opsd/num_tokens": 0,
                "opsd/sampled_tokens": 0,
                "opsd/batch_size": int(batch_size),
                "opsd/valid_rows": int(total_rows),
            }

        # Gradient clipping and optimizer step
        grad_clip = self.config.actor.get("grad_clip", 1.0)
        if isinstance(self.actor_module_fsdp, FSDP):
            grad_norm = self.actor_module_fsdp.clip_grad_norm_(max_norm=grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.actor_module_fsdp.parameters(), max_norm=grad_clip
            )

        if hasattr(grad_norm, "full_tensor"):
            grad_norm = grad_norm.full_tensor()

        grad_norm_val = float(grad_norm.detach().item())
        grad_clip_ratio = min(1.0, grad_clip / max(grad_norm_val, 1e-8))

        if torch.isfinite(grad_norm):
            self.actor_optimizer.step()
        else:
            logger.warning("Non-finite grad_norm (%.4f), skipping step", grad_norm_val)
            self.actor_optimizer.zero_grad()

        metrics = {
            "opsd/loss": total_loss / max(1, active_micro_batches),
            "opsd/kl_recovery_loss": total_kl_recovery_loss / max(1, active_micro_batches),
            "opsd/entropy": total_entropy_sum / max(1, total_tokens),
            "opsd/grad_norm": grad_norm_val,
            "opsd/grad_clip_ratio": grad_clip_ratio,
            "opsd/num_tokens": int(total_tokens),
            "opsd/sampled_tokens": int(total_sampled_tokens),
            "opsd/batch_size": batch_size,
            "opsd/valid_rows": int(total_rows),
        }
        if n_dpo_batches > 0:
            metrics.update({
                "dpo/enabled": 1.0,
                "dpo/loss": total_dpo_loss / n_dpo_batches,
                "dpo/margin": total_dpo_margin / n_dpo_batches,
                "dpo/beta": float(dpo_beta),
                "dpo/loss_weight": float(dpo_loss_weight),
                "dpo/kl_weight": float(dpo_kl_weight),
                "dpo/chosen_tokens": int(total_dpo_tokens_w),
                "dpo/rejected_tokens": int(total_dpo_tokens_l),
            })
        metrics.update(kl_clip_metrics)
        n_iewd_batches = int(iewd_metrics.pop("_iewd_batches", 0))
        if n_iewd_batches > 0:
            for key in list(iewd_metrics.keys()):
                if key.startswith("opsd/iewd_"):
                    iewd_metrics[key] /= n_iewd_batches
            metrics["opsd/iewd_enabled"] = 1.0
            metrics.update(iewd_metrics)
        return metrics

    def _sequence_logprobs_padded(
        self,
        model,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        *,
        chunk_size: int = 512,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-sample summed log-probs over ``loss_mask`` response tokens."""
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            )
            logits = outputs.logits
            del outputs

        shift_logits = logits[:, :-1, :]
        target_ids = input_ids[:, 1:]
        shift_loss_mask = loss_mask[:, 1:].bool()
        del logits

        bsz = input_ids.shape[0]
        token_counts = shift_loss_mask.sum(dim=1).long()
        if int(token_counts.sum().item()) == 0:
            return (
                torch.zeros(bsz, device=input_ids.device, dtype=torch.float32),
                token_counts,
            )

        # Boolean indexing avoids materializing a full (B*S, V) copy.  The old
        # reshape path could allocate several GiB when S was padded to max_length.
        selected_logits = shift_logits[shift_loss_mask]
        selected_targets = target_ids[shift_loss_mask]
        token_logps = []
        for logit_chunk, target_chunk in zip(
            selected_logits.split(chunk_size, dim=0),
            selected_targets.split(chunk_size, dim=0),
            strict=True,
        ):
            logit_chunk = logit_chunk.float()
            target_logit = logit_chunk.gather(
                dim=-1, index=target_chunk.unsqueeze(-1),
            ).squeeze(-1)
            token_logps.append(target_logit - torch.logsumexp(logit_chunk, dim=-1))
        flat_token_logps = torch.cat(token_logps, dim=0)

        per_sample = []
        offset = 0
        for count in token_counts.tolist():
            if count == 0:
                per_sample.append(torch.tensor(0.0, device=input_ids.device))
            else:
                per_sample.append(flat_token_logps[offset: offset + count].sum())
                offset += count
        return torch.stack(per_sample), token_counts

    def _sequence_logprobs_unpadded(
        self,
        model,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        *,
        chunk_size: int = 512,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-sample response log-probs using remove-padding/ulysses path."""
        input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(
            input_ids.unsqueeze(-1), attention_mask,
        )
        input_ids_rmpad = input_ids_rmpad.transpose(0, 1)

        position_ids_rmpad = index_first_axis(
            rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
        ).transpose(0, 1)

        use_ulysses = self.ulysses_sequence_parallel_size > 1
        if use_ulysses:
            input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                input_ids_rmpad,
                position_ids_rmpad=position_ids_rmpad,
                sp_size=self.ulysses_sequence_parallel_size,
            )

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(
                input_ids=input_ids_rmpad,
                attention_mask=None,
                position_ids=position_ids_rmpad,
                use_cache=False,
            )
            logits_rmpad = outputs.logits.squeeze(0)
            del outputs

        if use_ulysses:
            logits_rmpad = gather_outputs_and_unpad(
                logits_rmpad,
                gather_dim=0,
                unpad_dim=0,
                padding_size=pad_size,
            )

        ids_rmpad = input_ids.reshape(-1)[indices]
        target_ids_rmpad = _shift_ids_within_sequences(ids_rmpad, cu_seqlens)
        loss_mask_rmpad = loss_mask.reshape(-1)[indices]
        shifted_mask = _shift_loss_mask_right_per_sequence(loss_mask_rmpad, cu_seqlens).bool()
        token_counts = loss_mask[:, 1:].sum(dim=1).long()
        bsz = input_ids.shape[0]
        if int(token_counts.sum().item()) == 0:
            return (
                torch.zeros(bsz, device=input_ids.device, dtype=torch.float32),
                token_counts,
            )

        selected_logits = logits_rmpad[shifted_mask]
        selected_targets = target_ids_rmpad[shifted_mask]
        token_logps = []
        for logit_chunk, target_chunk in zip(
            selected_logits.split(chunk_size, dim=0),
            selected_targets.split(chunk_size, dim=0),
            strict=True,
        ):
            logit_chunk = logit_chunk.float()
            target_logit = logit_chunk.gather(
                dim=-1, index=target_chunk.unsqueeze(-1),
            ).squeeze(-1)
            token_logps.append(target_logit - torch.logsumexp(logit_chunk, dim=-1))
        flat_token_logps = torch.cat(token_logps, dim=0)

        per_sample = []
        offset = 0
        for count in token_counts.tolist():
            if count == 0:
                per_sample.append(torch.tensor(0.0, device=input_ids.device))
            else:
                per_sample.append(flat_token_logps[offset: offset + count].sum())
                offset += count
        return torch.stack(per_sample), token_counts

    def _extract_response_target_ids_padded(self, input_ids, loss_mask):
        """Extract next-token target IDs at response positions (padded path)."""
        target_ids = input_ids[:, 1:]
        shift_mask = loss_mask[:, 1:]
        flat_target = target_ids.reshape(-1)
        flat_mask = shift_mask.reshape(-1)
        return flat_target[flat_mask.nonzero(as_tuple=True)[0]]

    def _extract_response_target_ids_unpadded(self, input_ids, attention_mask, loss_mask):
        """Extract next-token target IDs at response positions (unpadded path)."""
        _, indices, cu_seqlens, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)
        ids_rmpad = input_ids.reshape(-1)[indices]
        target_ids_rmpad = _shift_ids_within_sequences(ids_rmpad, cu_seqlens)
        loss_mask_rmpad = loss_mask.reshape(-1)[indices]
        shifted_mask = _shift_loss_mask_right_per_sequence(loss_mask_rmpad, cu_seqlens)
        return target_ids_rmpad[shifted_mask.nonzero(as_tuple=True)[0]]

    def _forward_logits_padded(self, model, input_ids, attention_mask, position_ids, loss_mask):
        """Forward pass returning response-position logits (padded path).

        Returns: (N_response_tokens, vocab_size)
        """
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            )
            logits = outputs.logits
            del outputs

        # Shift for next-token prediction
        shift_logits = logits[:, :-1, :]
        shift_loss_mask = loss_mask[:, 1:]
        del logits

        B, S, V = shift_logits.shape
        flat_logits = shift_logits.reshape(B * S, V)
        flat_mask = shift_loss_mask.reshape(B * S)
        del shift_logits

        response_indices = flat_mask.nonzero(as_tuple=True)[0]
        return flat_logits[response_indices]

    def _forward_logits_unpadded(self, model, input_ids, attention_mask, position_ids, loss_mask):
        """Forward pass returning response-position logits (unpadded/flash_attn path).

        Returns: (N_response_tokens, vocab_size)
        """
        input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)
        input_ids_rmpad = input_ids_rmpad.transpose(0, 1)

        position_ids_rmpad = index_first_axis(
            rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
        ).transpose(0, 1)

        use_ulysses = self.ulysses_sequence_parallel_size > 1
        if use_ulysses:
            input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                input_ids_rmpad,
                position_ids_rmpad=position_ids_rmpad,
                sp_size=self.ulysses_sequence_parallel_size,
            )

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(
                input_ids=input_ids_rmpad,
                attention_mask=None,
                position_ids=position_ids_rmpad,
                use_cache=False,
            )
            logits_rmpad = outputs.logits.squeeze(0)
            del outputs

        if use_ulysses:
            logits_rmpad = gather_outputs_and_unpad(
                logits_rmpad,
                gather_dim=0,
                unpad_dim=0,
                padding_size=pad_size,
            )

        loss_mask_flat = loss_mask.reshape(-1)
        loss_mask_rmpad = loss_mask_flat[indices]

        shifted_loss_mask = _shift_loss_mask_right_per_sequence(loss_mask_rmpad, cu_seqlens)
        response_indices = shifted_loss_mask.nonzero(as_tuple=True)[0]
        return logits_rmpad[response_indices]
