"""
Build paired teacher/student batches for OPSDM (memory harness self-distillation).

Student: retrieved_context + current_chunk (from raw_prompt).
Teacher:  same + privileged JSON harness context (from harness output).
OPSD uses the on-policy student response (rejected trajectory) for recovery KL.
Optional DPO adds a privileged teacher response (chosen trajectory) while keeping
strict prompt isolation for student vs. reference log-probability forwards.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
from transformers import PreTrainedTokenizer

from verl.protocol import DataProto

from harnesses.memory.harness import build_teacher_user_content

logger = logging.getLogger(__name__)


def _response_token_loss_mask_excluding_eos(
    response_ids: list[int],
    tokenizer: PreTrainedTokenizer,
) -> list[int]:
    """Loss on all response tokens except trailing EOS (if present)."""
    if not response_ids:
        return []
    mask = [1] * len(response_ids)
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        return mask
    for i in range(len(response_ids) - 1, -1, -1):
        if response_ids[i] == eos_id:
            mask[i] = 0
        else:
            break
    return mask


def _build_sequence_from_token_ids(
    prompt_ids: list[int],
    response_ids: torch.Tensor,
    response_token_mask: Optional[list[int]],
    max_length: int,
    pad_token_id: int,
) -> Optional[dict]:
    response_ids_list = response_ids.tolist()
    if not response_ids_list:
        return None

    if len(response_ids_list) >= max_length:
        response_ids_list = response_ids_list[: max_length - 1]
        if response_token_mask is not None:
            response_token_mask = response_token_mask[: max_length - 1]

    max_prompt_len = max_length - len(response_ids_list)
    prompt_ids = prompt_ids[-max_prompt_len:]
    full_ids = prompt_ids + response_ids_list

    if response_token_mask is not None:
        loss_mask = [0] * len(prompt_ids) + [int(m) for m in response_token_mask]
    else:
        loss_mask = [0] * len(prompt_ids) + [1] * len(response_ids_list)

    seq_len = len(full_ids)
    if seq_len < 2:
        return None

    pad_len = max_length - seq_len
    return {
        "input_ids": torch.tensor(full_ids + [pad_token_id] * pad_len, dtype=torch.long),
        "attention_mask": torch.tensor([1] * seq_len + [0] * pad_len, dtype=torch.long),
        "position_ids": torch.tensor(list(range(seq_len)) + [0] * pad_len, dtype=torch.long),
        "loss_mask": torch.tensor(loss_mask + [0] * pad_len, dtype=torch.float32),
    }


def _encode_response_text(text: str, tokenizer: PreTrainedTokenizer) -> torch.Tensor:
    ids = tokenizer.encode(text or "", add_special_tokens=False)
    return torch.tensor(ids, dtype=torch.long)


def _normalize_extra_info(extra) -> dict:
    if extra is None:
        return {}
    if hasattr(extra, "item"):
        try:
            extra = extra.item()
        except Exception:
            pass
    return extra if isinstance(extra, dict) else {}


def _get_response_mask(batch: DataProto) -> torch.Tensor:
    if "response_mask" in batch.batch:
        return batch.batch["response_mask"]
    response_length = batch.batch["responses"].shape[1]
    return batch.batch["attention_mask"][:, -response_length:]


def _response_token_loss_mask(
    response_ids: list[int],
    tokenizer: PreTrainedTokenizer,
    *,
    mask_memory_operations_only: bool,
    mask_thinking_tokens: bool,
) -> list[int]:
    """Build per-token KL mask: exclude thinking; optionally exclude EOS only."""
    if mask_thinking_tokens:
        from harnesses.qwen3_thinking import answer_region_mask, split_response_token_ids

        region_mask = answer_region_mask(response_ids, tokenizer)
        _, answer_ids = split_response_token_ids(response_ids, tokenizer)
        if not answer_ids:
            return [0] * len(response_ids)

        if mask_memory_operations_only:
            eos_mask = _response_token_loss_mask_excluding_eos(answer_ids, tokenizer)
            n_prefix = len(response_ids) - len(answer_ids)
            full_mask = [0] * n_prefix + eos_mask
            return [int(r and o) for r, o in zip(region_mask, full_mask, strict=True)]

        return region_mask

    if mask_memory_operations_only:
        return _response_token_loss_mask_excluding_eos(response_ids, tokenizer)
    return [1] * len(response_ids)


def _get_teacher_messages(student_messages: list[dict], harness_out: dict) -> list[dict]:
    harness_xml = harness_out.get("harness_xml") or ""
    if not harness_xml and harness_out.get("trace"):
        trace = harness_out["trace"]
        harness_xml = (trace.get("harness") or {}).get("xml", "")

    student_user = ""
    for msg in reversed(student_messages):
        if msg.get("role") == "user":
            student_user = msg.get("content", "")
            break

    teacher_user = build_teacher_user_content(student_user, harness_xml)

    teacher_messages = []
    replaced = False
    for msg in student_messages:
        if msg.get("role") == "user" and not replaced:
            teacher_messages.append({"role": "user", "content": teacher_user})
            replaced = True
        else:
            teacher_messages.append(dict(msg))
    if not replaced:
        teacher_messages.append({"role": "user", "content": teacher_user})
    return teacher_messages


def build_opsdm_batch_from_verl_batch(
    batch: DataProto,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 16384,
    harness_outputs: Optional[list[dict]] = None,
    apply_chat_template_kwargs: Optional[dict] = None,
    teacher_apply_chat_template_kwargs: Optional[dict] = None,
    sample_weights: Optional[torch.Tensor] = None,
    max_response_kl_tokens: Optional[int] = None,
    mask_memory_operations_only: bool = False,
    mask_thinking_tokens: bool = False,
    dpo_enabled: bool = False,
) -> Optional[DataProto]:
    if len(batch) == 0:
        return None
    if "raw_prompt" not in batch.non_tensor_batch:
        raise KeyError("OPSDM requires data.return_raw_chat=True")
    if "responses" not in batch.batch:
        raise KeyError("OPSDM requires rollout responses")

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    response_mask = _get_response_mask(batch)
    student_chat_kwargs = dict(apply_chat_template_kwargs or {})
    teacher_chat_kwargs = dict(teacher_apply_chat_template_kwargs or student_chat_kwargs)
    student_seqs = []
    teacher_seqs = []
    dpo_student_chosen_seqs = []
    dpo_student_rejected_seqs = []
    dpo_ref_chosen_seqs = []
    dpo_ref_rejected_seqs = []
    kept_indices = []
    skipped = 0

    raw_prompts = batch.non_tensor_batch["raw_prompt"]
    extra_infos = batch.non_tensor_batch.get("extra_info", [])
    responses = batch.batch["responses"]

    for sample_idx, (raw_prompt, response_ids, sample_response_mask) in enumerate(zip(
        raw_prompts, responses, response_mask, strict=True,
    )):
        student_messages = list(raw_prompt)
        valid_response_ids = response_ids[sample_response_mask.bool()]

        if len(student_messages) == 0 or valid_response_ids.numel() == 0:
            skipped += 1
            continue

        harness_out = None
        if harness_outputs is not None and sample_idx < len(harness_outputs):
            harness_out = harness_outputs[sample_idx]
        if harness_out is None or (
            not harness_out.get("harness_xml") and not harness_out.get("trace")
        ):
            skipped += 1
            continue

        kl_response_ids = valid_response_ids
        if max_response_kl_tokens is not None and valid_response_ids.numel() > max_response_kl_tokens:
            kl_response_ids = valid_response_ids[:max_response_kl_tokens]

        resp_list = kl_response_ids.tolist()
        per_tok_mask = None
        if mask_memory_operations_only or mask_thinking_tokens:
            per_tok_mask = _response_token_loss_mask(
                resp_list,
                tokenizer,
                mask_memory_operations_only=mask_memory_operations_only,
                mask_thinking_tokens=mask_thinking_tokens,
            )

        student_prompt_ids = tokenizer.apply_chat_template(
            student_messages, add_generation_prompt=True, tokenize=True, **student_chat_kwargs,
        )
        s_seq = _build_sequence_from_token_ids(
            student_prompt_ids, kl_response_ids, per_tok_mask, max_length, pad_token_id,
        )
        if s_seq is None:
            skipped += 1
            continue

        teacher_messages = _get_teacher_messages(student_messages, harness_out)
        teacher_prompt_ids = tokenizer.apply_chat_template(
            teacher_messages, add_generation_prompt=True, tokenize=True, **teacher_chat_kwargs,
        )
        t_seq = _build_sequence_from_token_ids(
            teacher_prompt_ids, kl_response_ids, per_tok_mask, max_length, pad_token_id,
        )
        if t_seq is None:
            skipped += 1
            continue

        if dpo_enabled:
            extra = (
                _normalize_extra_info(extra_infos[sample_idx])
                if sample_idx < len(extra_infos) else {}
            )
            chosen_text = (extra.get("teacher_memory_operations") or "").strip()
            chosen_response_ids = _encode_response_text(chosen_text, tokenizer)
            if chosen_response_ids.numel() == 0:
                skipped += 1
                continue

            # DPO log-probs are over the full completion, independent of the
            # selective OPSD recovery mask.
            dpo_s_w = _build_sequence_from_token_ids(
                student_prompt_ids, chosen_response_ids, None, max_length, pad_token_id,
            )
            dpo_s_l = _build_sequence_from_token_ids(
                student_prompt_ids, kl_response_ids, None, max_length, pad_token_id,
            )
            dpo_r_w = _build_sequence_from_token_ids(
                teacher_prompt_ids, chosen_response_ids, None, max_length, pad_token_id,
            )
            dpo_r_l = _build_sequence_from_token_ids(
                teacher_prompt_ids, kl_response_ids, None, max_length, pad_token_id,
            )
            if any(x is None for x in (dpo_s_w, dpo_s_l, dpo_r_w, dpo_r_l)):
                skipped += 1
                continue

        student_seqs.append(s_seq)
        teacher_seqs.append(t_seq)
        if dpo_enabled:
            dpo_student_chosen_seqs.append(dpo_s_w)
            dpo_student_rejected_seqs.append(dpo_s_l)
            dpo_ref_chosen_seqs.append(dpo_r_w)
            dpo_ref_rejected_seqs.append(dpo_r_l)
        kept_indices.append(sample_idx)

    if skipped:
        logger.warning("OPSDM batch: kept %d, skipped %d", len(student_seqs), skipped)
    if not student_seqs:
        return None

    batch_dict = {}
    for prefix, seqs in [("teacher_", teacher_seqs), ("student_", student_seqs)]:
        for key in ("input_ids", "attention_mask", "position_ids", "loss_mask"):
            batch_dict[f"{prefix}{key}"] = torch.stack([s[key] for s in seqs])
    if dpo_enabled:
        for prefix, seqs in [
            ("dpo_student_chosen_", dpo_student_chosen_seqs),
            ("dpo_student_rejected_", dpo_student_rejected_seqs),
            ("dpo_ref_chosen_", dpo_ref_chosen_seqs),
            ("dpo_ref_rejected_", dpo_ref_rejected_seqs),
        ]:
            for key in ("input_ids", "attention_mask", "position_ids", "loss_mask"):
                batch_dict[f"{prefix}{key}"] = torch.stack([s[key] for s in seqs])
    batch_dict["valid_row_mask"] = torch.ones(len(student_seqs), dtype=torch.bool)
    if sample_weights is not None:
        batch_dict["sample_weights"] = sample_weights[kept_indices]
    return DataProto.from_single_dict(batch_dict)
