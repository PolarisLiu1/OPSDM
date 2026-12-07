"""Ray initialization compatible with MemAgent verl and newer verl (constants_ppo)."""

from __future__ import annotations

import os

from omegaconf import OmegaConf


def _opsdm_train_paths() -> tuple[str, str]:
    """Return (opsdm_train_root, src_root) for imports: harnesses + opsdm package."""
    src_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_root = os.path.dirname(src_root)
    return train_root, src_root


def _merged_pythonpath() -> str:
    train_root, src_root = _opsdm_train_paths()
    parts: list[str] = []
    for p in (train_root, src_root, os.environ.get("PYTHONPATH", "")):
        p = (p or "").strip()
        if not p:
            continue
        for segment in p.split(os.pathsep):
            segment = segment.strip()
            if segment and segment not in parts:
                parts.append(segment)
    return os.pathsep.join(parts)


def _default_runtime_env() -> dict:
    env_vars = {
        "TOKENIZERS_PARALLELISM": "true",
        "NCCL_DEBUG": "WARN",
        "VLLM_LOGGING_LEVEL": "WARN",
        "PYTHONPATH": _merged_pythonpath(),
    }
    try:
        from verl.trainer.constants_ppo import get_ppo_ray_runtime_env

        raw = get_ppo_ray_runtime_env()
        if OmegaConf.is_config(raw):
            base = OmegaConf.to_container(raw, resolve=True) or {}
        elif isinstance(raw, dict):
            base = dict(raw)
        else:
            base = {}
        base_vars = dict(base.get("env_vars") or {})
        # Ray workers must see opsdm / harnesses; driver PYTHONPATH is not inherited.
        base_vars["PYTHONPATH"] = _merged_pythonpath()
        base["env_vars"] = base_vars
        return base
    except ImportError:
        return {"env_vars": env_vars}


def _ray_init_section(config) -> dict:
    merged = {}
    if OmegaConf.select(config, "ray_init") is not None:
        merged.update(OmegaConf.to_container(config.ray_init, resolve=True) or {})
    if OmegaConf.select(config, "ray_kwargs.ray_init") is not None:
        merged.update(OmegaConf.to_container(config.ray_kwargs.ray_init, resolve=True) or {})
    return merged


def init_ray_from_config(config) -> None:
    import ray

    if ray.is_initialized():
        return

    default_runtime_env = _default_runtime_env()
    ray_init_kwargs = dict(_ray_init_section(config))
    runtime_env_kwargs = ray_init_kwargs.pop("runtime_env", {}) or {}
    runtime_env = OmegaConf.merge(
        OmegaConf.create(default_runtime_env),
        OmegaConf.create(runtime_env_kwargs),
    )
    runtime_env = OmegaConf.to_container(runtime_env, resolve=True) or {}
    env_vars = dict(runtime_env.get("env_vars") or {})
    env_vars["PYTHONPATH"] = _merged_pythonpath()
    runtime_env["env_vars"] = env_vars
    ray_init_kwargs["runtime_env"] = runtime_env

    if ray_init_kwargs.get("num_cpus") is None and "num_cpus" not in _ray_init_section(config):
        # MemAgent ppo_trainer uses ray_init.num_cpus at top level
        pass

    ray.init(**ray_init_kwargs)
