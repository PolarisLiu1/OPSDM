"""Local BGE-M3 dense embeddings (FlagEmbedding), L2-normalized for cosine similarity."""

from __future__ import annotations

import gc
import logging
import os
from contextlib import contextmanager
from typing import Callable, Iterator

import numpy as np

logger = logging.getLogger(__name__)


class BGEEmbedder:
    """Wrapper around BGE model that supports explicit unloading to free GPU memory."""

    def __init__(
        self,
        model_path: str,
        *,
        use_fp16: bool = True,
        encode_batch_size: int = 8,
        max_length: int = 8192,
        devices: str | int | list[str] | list[int] | None = None,
    ):
        self.model_path = model_path
        self.use_fp16 = use_fp16
        self.encode_batch_size = max(1, encode_batch_size)
        self.max_length = max_length
        raw = devices if devices is not None else _default_bge_device()
        self.devices = _normalize_flag_devices(raw)
        self._model = None
        self._model_type: str = "none"

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        model_kwargs: dict = {"use_fp16": self.use_fp16}
        if self.devices is not None:
            model_kwargs["devices"] = self.devices
        try:
            import torch

            logger.info(
                "BGEEmbedder load: path=%s devices=%s cuda_available=%s "
                "cuda_count=%s CUDA_VISIBLE_DEVICES=%s",
                self.model_path,
                self.devices,
                torch.cuda.is_available(),
                torch.cuda.device_count() if torch.cuda.is_available() else 0,
                os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
            )
        except Exception:
            pass
        try:
            from FlagEmbedding import BGEM3FlagModel

            self._model = BGEM3FlagModel(self.model_path, **model_kwargs)
            self._model_type = "flag"
            logger.info(
                "BGEEmbedder loaded: FlagEmbedding (%s) fp16=%s devices=%s",
                self.model_path, self.use_fp16, self.devices,
            )
        except Exception as exc:
            logger.warning("FlagEmbedding failed (%s); trying sentence-transformers", exc)
            from sentence_transformers import SentenceTransformer

            st_device = self.devices if isinstance(self.devices, str) else _default_bge_device()
            self._model = SentenceTransformer(self.model_path, device=st_device)
            self._model_type = "st"
            logger.info(
                "BGEEmbedder loaded: SentenceTransformer fallback (%s) device=%s",
                self.model_path, st_device,
            )

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        self._ensure_loaded()
        batch_size = max(self.encode_batch_size, len(texts))
        with _silence_embedding_progress():
            if self._model_type == "flag":
                raw = self._model.encode(
                    texts,
                    batch_size=batch_size,
                    max_length=self.max_length,
                )
                if isinstance(raw, dict):
                    mat = _dense_from_bge_encode_output(raw)
                else:
                    mat = np.asarray(raw, dtype=np.float32)
            else:
                mat = np.asarray(
                    self._model.encode(
                        texts,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                        batch_size=min(self.encode_batch_size, len(texts)),
                    ),
                    dtype=np.float32,
                )
        return _l2_normalize(mat)

    def unload(self) -> None:
        """Release model from GPU memory."""
        if self._model is None:
            return
        logger.info("BGEEmbedder unloading model to free GPU memory")
        try:
            import torch

            if self._model_type == "flag" and hasattr(self._model, "model"):
                self._model.model.cpu()
            elif self._model_type == "st":
                self._model.to("cpu")
        except Exception:
            pass
        del self._model
        self._model = None
        self._model_type = "none"
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def __del__(self):
        self.unload()


@contextmanager
def _silence_embedding_progress() -> Iterator[None]:
    """Suppress tqdm / HF progress bars during BGE encode (eval + data prep)."""
    old_tqdm = os.environ.get("TQDM_DISABLE")
    old_hf = os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS")
    os.environ["TQDM_DISABLE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    try:
        yield
    finally:
        if old_tqdm is None:
            os.environ.pop("TQDM_DISABLE", None)
        else:
            os.environ["TQDM_DISABLE"] = old_tqdm
        if old_hf is None:
            os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)
        else:
            os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = old_hf


def _dense_from_bge_encode_output(raw: dict) -> np.ndarray:
    """Extract dense embeddings from BGEM3FlagModel.encode() dict (avoid ``or`` on ndarrays)."""
    for key in ("dense_vecs", "dense_vec", "dense"):
        if key not in raw:
            continue
        val = raw[key]
        if val is None:
            continue
        return np.asarray(val, dtype=np.float32)
    raise KeyError(f"BGE encode dict missing dense vectors; keys={list(raw.keys())}")


def _default_bge_device() -> str | None:
    """Single-GPU default; avoid FlagEmbedding multi-GPU process pool (very slow)."""
    env = (
        os.environ.get("EMBEDDING_DEVICE", "").strip()
        or os.environ.get("REPLAY_EMBEDDING_DEVICE", "").strip()
    )
    if env:
        return env
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    return None


def _normalize_flag_devices(
    devices: str | int | list[str] | list[int] | None,
) -> str | int | list[str] | list[int] | None:
    """Pin FlagEmbedding to one device (multi-GPU pool is extremely slow)."""
    if devices is None:
        return None
    if isinstance(devices, (list, tuple)):
        if not devices:
            return None
        devices = devices[0]
    if isinstance(devices, int):
        return f"cuda:{devices}"
    text = str(devices).strip()
    if not text:
        return None
    # "4" → "cuda:4"
    if text.isdigit():
        return f"cuda:{text}"
    return text


def load_bge_m3_embedder(
    model_path: str = "BAAI/bge-m3",
    *,
    use_fp16: bool = True,
    encode_batch_size: int = 8,
    max_length: int = 8192,
    devices: str | int | list[str] | list[int] | None = None,
) -> Callable[[list[str]], np.ndarray]:
    """Return ``encode(texts) -> (N, D)`` float32, unit-normalized."""
    encode_batch_size = max(1, encode_batch_size)
    if devices is None:
        devices = _default_bge_device()
    devices = _normalize_flag_devices(devices)
    model_kwargs: dict = {"use_fp16": use_fp16}
    if devices is not None:
        model_kwargs["devices"] = devices
    try:
        import torch

        logger.info(
            "BGE load: path=%s devices=%s cuda_available=%s cuda_count=%s "
            "CUDA_VISIBLE_DEVICES=%s",
            model_path,
            devices,
            torch.cuda.is_available(),
            torch.cuda.device_count() if torch.cuda.is_available() else 0,
            os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        )
    except Exception:
        pass
    try:
        from FlagEmbedding import BGEM3FlagModel

        model = BGEM3FlagModel(model_path, **model_kwargs)
        logger.info(
            "Embedder: FlagEmbedding BGEM3FlagModel (%s) fp16=%s devices=%s batch=%d max_len=%d",
            model_path, use_fp16, devices, encode_batch_size, max_length,
        )

        def encode(texts: list[str]) -> np.ndarray:
            if not texts:
                return np.zeros((0, 0), dtype=np.float32)
            # Batch all texts in one call; keep batch_size >= len so FlagEmbedding
            # disables its per-call tqdm for small lists.
            batch_size = max(encode_batch_size, len(texts))
            with _silence_embedding_progress():
                raw = model.encode(
                    texts,
                    batch_size=batch_size,
                    max_length=max_length,
                )
            if isinstance(raw, dict):
                mat = _dense_from_bge_encode_output(raw)
            else:
                mat = np.asarray(raw, dtype=np.float32)
            return _l2_normalize(mat)

        return encode
    except Exception as exc:
        logger.warning("FlagEmbedding failed (%s); trying sentence-transformers", exc)

    from sentence_transformers import SentenceTransformer

    st_device = devices if isinstance(devices, str) else _default_bge_device()
    st = SentenceTransformer(model_path, device=st_device)
    logger.info("Embedder: SentenceTransformer fallback (%s) device=%s", model_path, st_device)

    def encode_st(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        with _silence_embedding_progress():
            return np.asarray(
                st.encode(
                    texts,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    batch_size=min(max(encode_batch_size, 1), max(len(texts), 1)),
                ),
                dtype=np.float32,
            )

    return encode_st

def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    if mat.size == 0:
        return mat
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9
    return (mat / norms).astype(np.float32)
