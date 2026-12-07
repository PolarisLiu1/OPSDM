"""Lightweight RL dataset helper (avoids importing verl.trainer.main_ppo side effects)."""


def configured_val_files(data_config) -> bool:
    """True when data.val_files is a non-empty path (not null / none / empty)."""
    val_files = data_config.get("val_files")
    if val_files is None:
        return False
    if isinstance(val_files, (list, tuple)):
        paths = [str(p).strip() for p in val_files if p is not None and str(p).strip()]
        return bool(paths)
    path = str(val_files).strip()
    if not path or path.lower() in {"null", "none", "~", "''", '""'}:
        return False
    return True


def create_rl_dataset(data_paths, data_config, tokenizer, processor, is_train=True, max_samples: int = -1):
    from verl.utils.dataset.rl_dataset import get_dataset_class

    dataset_cls = get_dataset_class(data_config)
    return dataset_cls(
        data_files=data_paths,
        tokenizer=tokenizer,
        processor=processor,
        config=data_config,
        max_samples=max_samples,
    )
