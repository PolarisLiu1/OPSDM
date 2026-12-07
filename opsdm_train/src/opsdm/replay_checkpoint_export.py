"""Export FSDP actor weights to HuggingFace format for external replay vLLM."""

from __future__ import annotations

import json
import logging
import os
import shutil
import time

import torch
import torch.distributed as dist
from accelerate import init_empty_weights
from transformers import GenerationConfig

from verl.utils.fs import local_mkdir_safe
from verl.utils.fsdp_utils import fsdp_version, get_fsdp_full_state_dict

logger = logging.getLogger(__name__)

REPLAY_READY_FILENAME = ".replay_ready"
REPLAY_CKPT_SUBDIR = "replay_ckpt"


def _replay_checkpoint_marker(path: str) -> str:
    return os.path.join(path, "config.json")


def write_replay_ready(active_dir: str, *, global_step: int) -> None:
    """Update ``.replay_ready`` beside the active replay checkpoint directory."""
    ready_path = os.path.join(
        os.path.dirname(os.path.abspath(active_dir)),
        REPLAY_READY_FILENAME,
    )
    ready_payload = {
        "global_step": int(global_step),
        "checkpoint_dir": os.path.abspath(active_dir),
        "updated_at": time.time(),
    }
    with open(ready_path, "w", encoding="utf-8") as f:
        json.dump(ready_payload, f, indent=2)


def _copy_tree_atomic(src_dir: str, dst_dir: str) -> None:
    """Copy ``src_dir`` to ``dst_dir`` via a staging directory."""
    src_dir = os.path.abspath(src_dir)
    dst_dir = os.path.abspath(dst_dir)
    staging = f"{dst_dir}.staging"
    if os.path.isdir(staging):
        shutil.rmtree(staging)
    shutil.copytree(src_dir, staging)
    if os.path.isdir(dst_dir):
        shutil.rmtree(dst_dir)
    os.rename(staging, dst_dir)


def snapshot_replay_checkpoint(active_dir: str, dst_dir: str) -> bool:
    """Persist the active replay HF checkpoint under a training step folder."""
    active_dir = os.path.abspath(active_dir)
    dst_dir = os.path.abspath(dst_dir)
    if not os.path.isfile(_replay_checkpoint_marker(active_dir)):
        logger.warning("Skip replay snapshot: missing config.json in %s", active_dir)
        return False
    logger.info("Snapshot replay checkpoint: %s -> %s", active_dir, dst_dir)
    _copy_tree_atomic(active_dir, dst_dir)
    return True


def restore_replay_checkpoint(step_folder: str, active_dir: str, *, global_step: int) -> bool:
    """Restore active replay checkpoint from ``global_step_*/replay_ckpt``."""
    src_dir = os.path.join(os.path.abspath(step_folder), REPLAY_CKPT_SUBDIR)
    active_dir = os.path.abspath(active_dir)
    if not os.path.isfile(_replay_checkpoint_marker(src_dir)):
        logger.info("No saved replay checkpoint at %s", src_dir)
        return False
    logger.info(
        "Restoring replay checkpoint for step %d: %s -> %s",
        global_step,
        src_dir,
        active_dir,
    )
    _copy_tree_atomic(src_dir, active_dir)
    write_replay_ready(active_dir, global_step=global_step)
    return True


def seed_replay_checkpoint_from_hf(local_path: str, model_path: str) -> bool:
    """Copy base HF weights into replay dir when it has not been exported yet."""
    os.makedirs(local_path, exist_ok=True)
    marker = os.path.join(local_path, "config.json")
    if os.path.isfile(marker):
        return False

    src = os.path.abspath(model_path)
    if not os.path.isdir(src):
        raise FileNotFoundError(f"MODEL_PATH not found for replay seed: {src}")

    logger.info("Seeding replay checkpoint from MODEL_PATH: %s -> %s", src, local_path)
    for name in os.listdir(src):
        src_path = os.path.join(src, name)
        dst_path = os.path.join(local_path, name)
        if os.path.isdir(src_path):
            if os.path.isdir(dst_path):
                shutil.rmtree(dst_path)
            shutil.copytree(src_path, dst_path)
        else:
            shutil.copy2(src_path, dst_path)
    return True


def export_fsdp_actor_to_hf(
    actor_module_fsdp,
    processing_class,
    local_path: str,
    *,
    global_step: int = 0,
    rank: int | None = None,
) -> None:
    """Gather FSDP actor weights on rank 0 and write a HuggingFace checkpoint.

    Writes atomically via a ``.staging`` directory, then updates ``.replay_ready``.
    """
    if rank is None:
        rank = dist.get_rank() if dist.is_initialized() else 0

    if fsdp_version(actor_module_fsdp) == 1:
        unwrap_model = actor_module_fsdp._fsdp_wrapped_module
    else:
        unwrap_model = actor_module_fsdp

    model_config = unwrap_model.config
    generation_config = None
    if unwrap_model.can_generate() and hasattr(model_config, "name_or_path") and model_config.name_or_path:
        try:
            generation_config = GenerationConfig.from_pretrained(model_config.name_or_path)
        except Exception:
            generation_config = None

    state_dict = get_fsdp_full_state_dict(actor_module_fsdp, offload_to_cpu=True, rank0_only=True)

    if rank == 0:
        staging_path = f"{local_path}.staging"
        if os.path.isdir(staging_path):
            shutil.rmtree(staging_path)
        local_mkdir_safe(staging_path)

        if "ForTokenClassification" in model_config.architectures[0]:
            from transformers import AutoModelForTokenClassification

            auto_model_cls = AutoModelForTokenClassification
        elif "ForCausalLM" in model_config.architectures[0]:
            from transformers import AutoModelForCausalLM

            auto_model_cls = AutoModelForCausalLM
        elif "ForConditionalGeneration" in model_config.architectures[0]:
            import transformers
            from packaging import version

            if version.parse(transformers.__version__) >= version.parse("4.54.0"):
                from transformers import AutoModelForImageTextToText

                auto_model_cls = AutoModelForImageTextToText
            else:
                from transformers import AutoModelForVision2Seq

                auto_model_cls = AutoModelForVision2Seq
        else:
            raise NotImplementedError(f"Unknown architecture {model_config.architectures}")

        with init_empty_weights():
            save_model = auto_model_cls.from_config(model_config, torch_dtype=torch.bfloat16)
        save_model.to_empty(device="cpu")

        if save_model.can_generate() and generation_config is not None:
            save_model.generation_config = generation_config

        save_model.save_pretrained(staging_path, state_dict=state_dict)
        if processing_class is not None:
            processing_class.save_pretrained(staging_path)
        model_config.save_pretrained(staging_path)

        del state_dict
        del save_model

        if os.path.isdir(local_path):
            shutil.rmtree(local_path)
        os.rename(staging_path, local_path)

        ready_path = os.path.join(os.path.dirname(os.path.abspath(local_path)), REPLAY_READY_FILENAME)
        write_replay_ready(local_path, global_step=global_step)
        logger.info(
            "Exported replay HF checkpoint to %s (global_step=%d)",
            os.path.abspath(local_path),
            global_step,
        )

    if dist.is_initialized():
        dist.barrier()
