"""Managed subprocess vLLM server for online student memory-prefix replay."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from typing import IO, Optional

logger = logging.getLogger(__name__)


class ReplayVLLMServerManager:
    """Start / restart a dedicated vLLM instance serving the replay HF checkpoint.

    vLLM cannot hot-reload a full model directory in place, so each checkpoint
    export triggers a subprocess restart. The trainer owns the lifecycle; users
  do not need a separate terminal.
    """

    def __init__(
        self,
        *,
        port: int = 8002,
        gpu: int | None = None,
        cuda_visible_devices: str | None = None,
        tensor_parallel_size: int = 1,
        max_model_len: int = 10000,
        gpu_memory_utilization: float = 0.75,
        log_path: str | None = None,
        startup_timeout_s: int = 900,
        served_model_name: str | None = None,
    ):
        self.port = int(port)
        self.gpu = gpu
        self.cuda_visible_devices = (cuda_visible_devices or "").strip() or None
        self.tensor_parallel_size = int(tensor_parallel_size)
        self.served_model_name = (served_model_name or "").strip() or None
        self.max_model_len = int(max_model_len)
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.log_path = log_path
        self.startup_timeout_s = int(startup_timeout_s)
        self._proc: subprocess.Popen | None = None
        self._log_file: IO | None = None
        self._served_path: str | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def is_healthy(self) -> bool:
        return self._is_healthy()

    def restart(self, serve_path: str, *, wait_timeout_s: float | None = None) -> None:
        """Restart vLLM to serve ``serve_path`` (HF checkpoint dir or model path)."""
        serve_path = os.path.abspath(serve_path)
        if not os.path.isdir(serve_path):
            raise FileNotFoundError(f"vLLM serve path not found: {serve_path}")

        if self._served_path == serve_path and self.is_running():
            if self.is_healthy():
                logger.info("Managed vLLM already serving %s", serve_path)
                return

        self.stop()
        self._start(serve_path)
        self._served_path = serve_path
        if wait_timeout_s is None:
            wait_timeout_s = float(self.startup_timeout_s)
        if wait_timeout_s > 0:
            self._wait_healthy(wait_timeout_s)
        logger.info("Managed vLLM ready at %s serving %s", self.base_url, serve_path)

    def wait_for_healthy(self, timeout_s: float = 30.0, *, poll_s: float = 2.0) -> bool:
        """Poll until the server responds, up to ``timeout_s`` seconds."""
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if not self.is_running():
                return False
            if self.is_healthy():
                return True
            time.sleep(poll_s)
        return self.is_running() and self.is_healthy()

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def stop(self, *, wait_timeout_s: float = 60.0) -> None:
        if self._proc is None:
            return
        pid = self._proc.pid
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        except Exception as exc:
            logger.warning("SIGTERM replay vLLM pid=%s failed: %s", pid, exc)
            try:
                self._proc.terminate()
            except Exception:
                pass

        deadline = time.time() + max(1.0, float(wait_timeout_s))
        remaining = max(1.0, deadline - time.time())
        try:
            self._proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except Exception:
                self._proc.kill()
            kill_remaining = max(1.0, deadline - time.time())
            try:
                self._proc.wait(timeout=kill_remaining)
            except subprocess.TimeoutExpired:
                logger.warning(
                    "Managed vLLM pid=%s did not exit within %.1fs after SIGKILL",
                    pid,
                    wait_timeout_s,
                )

        self._proc = None
        self._served_path = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def wait_until_fully_stopped(
        self,
        *,
        timeout_s: float = 120.0,
        poll_s: float = 0.25,
    ) -> None:
        """Poll until the managed vLLM subprocess and HTTP endpoint are gone."""
        deadline = time.time() + max(0.0, float(timeout_s))
        while time.time() < deadline:
            if self.is_running():
                time.sleep(poll_s)
                continue
            if not self.is_healthy():
                logger.info("Managed vLLM fully stopped (process and HTTP endpoint down)")
                return
            time.sleep(poll_s)
        raise TimeoutError(
            f"Managed vLLM on port {self.port} did not fully stop within {timeout_s}s "
            f"(running={self.is_running()} healthy={self.is_healthy()})",
        )

    @staticmethod
    def _parse_cuda_visible_devices(cuda_visible_devices: str | None) -> list[int]:
        if not cuda_visible_devices:
            return []
        out: list[int] = []
        for part in str(cuda_visible_devices).split(","):
            part = part.strip()
            if part.isdigit():
                out.append(int(part))
        return out

    @staticmethod
    def snapshot_gpu_memory_mib(
        cuda_visible_devices: str | None,
    ) -> dict[int, int]:
        """Return used MiB per physical device index."""
        devices = ReplayVLLMServerManager._parse_cuda_visible_devices(cuda_visible_devices)
        out: dict[int, int] = {}
        if not devices:
            return out
        try:
            import torch
        except Exception:
            return out
        if not torch.cuda.is_available():
            return out
        for dev in devices:
            if dev >= torch.cuda.device_count():
                continue
            free_b, total_b = torch.cuda.mem_get_info(dev)
            out[dev] = int((total_b - free_b) / (1024 * 1024))
        return out

    def wait_for_gpu_memory_clear(
        self,
        *,
        cuda_visible_devices: str | None = None,
        timeout_s: float = 120.0,
        poll_s: float = 0.5,
        max_used_mib: int = 512,
        baseline_mib: dict[int, int] | None = None,
        tolerance_mib: int = 1024,
    ) -> None:
        """Poll until aux vLLM VRAM is released.

        When ``baseline_mib`` is set (shared GPUs with colocated training vLLM),
        wait until each device is back within ``baseline + tolerance_mib``.
        Otherwise fall back to absolute ``max_used_mib`` (dedicated GPUs only).
        """
        devices = self._parse_cuda_visible_devices(
            cuda_visible_devices or self.cuda_visible_devices,
        )
        if not devices:
            logger.info("No CUDA devices configured for managed vLLM GPU clear check")
            return

        try:
            import torch
        except Exception as exc:
            logger.warning("torch unavailable for GPU clear poll: %s", exc)
            return

        if not torch.cuda.is_available():
            logger.warning("CUDA unavailable for GPU clear poll")
            return

        use_baseline = bool(baseline_mib)
        deadline = time.time() + max(0.0, float(timeout_s))
        last_peak_used_mib = -1
        last_peak_delta_mib = -1
        while time.time() < deadline:
            peak_used_mib = 0
            peak_delta_mib = 0
            try:
                cleared = True
                for dev in devices:
                    if dev >= torch.cuda.device_count():
                        continue
                    free_b, total_b = torch.cuda.mem_get_info(dev)
                    used_mib = int((total_b - free_b) / (1024 * 1024))
                    peak_used_mib = max(peak_used_mib, used_mib)
                    if use_baseline:
                        base = int(baseline_mib.get(dev, used_mib))
                        delta = used_mib - base
                        peak_delta_mib = max(peak_delta_mib, delta)
                        if delta > tolerance_mib:
                            cleared = False
                    elif used_mib > max_used_mib:
                        cleared = False
                last_peak_used_mib = peak_used_mib
                last_peak_delta_mib = peak_delta_mib
                if cleared:
                    for dev in devices:
                        if dev < torch.cuda.device_count():
                            with torch.cuda.device(dev):
                                torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    if use_baseline:
                        logger.info(
                            "Managed vLLM GPU memory returned to baseline on devices=%s "
                            "(peak_used_mib=%d peak_delta_mib=%d tolerance=%d)",
                            ",".join(str(d) for d in devices),
                            peak_used_mib,
                            peak_delta_mib,
                            tolerance_mib,
                        )
                    else:
                        logger.info(
                            "Managed vLLM GPU memory cleared on devices=%s (peak_used_mib=%d)",
                            ",".join(str(d) for d in devices),
                            peak_used_mib,
                        )
                    return
            except Exception as exc:
                logger.warning("GPU clear poll failed: %s", exc)
            time.sleep(poll_s)

        if use_baseline:
            raise TimeoutError(
                f"Managed vLLM GPU memory did not return to baseline on devices="
                f"{','.join(str(d) for d in devices)} within {timeout_s}s "
                f"(last_peak_used_mib={last_peak_used_mib} "
                f"last_peak_delta_mib={last_peak_delta_mib} tolerance={tolerance_mib})",
            )
        raise TimeoutError(
            f"Managed vLLM GPU memory not cleared on devices="
            f"{','.join(str(d) for d in devices)} within {timeout_s}s "
            f"(last_peak_used_mib={last_peak_used_mib})",
        )

    def _build_subprocess_env(self) -> dict[str, str]:
        """Environment for the replay vLLM child process.

        Replay vLLM must stay on the V1 engine. Parent training may set
        ``VLLM_ATTENTION_BACKEND=TORCH_SDPA`` for colocated rollout, but that
        forces vLLM to fall back to V0 (which cannot use TORCH_SDPA).
        Disable FlashInfer sampler for SM 12.x GPUs where JIT arch checks fail.
        """
        env = os.environ.copy()
        if self.cuda_visible_devices:
            env["CUDA_VISIBLE_DEVICES"] = self.cuda_visible_devices
        elif self.gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self.gpu)
        # V1 default attention; do not inherit TORCH_SDPA from the trainer shell.
        env.pop("VLLM_ATTENTION_BACKEND", None)
        env["VLLM_USE_FLASHINFER_SAMPLER"] = env.get("VLLM_USE_FLASHINFER_SAMPLER", "0")
        env.setdefault("VLLM_USE_V1", "1")
        env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        return env

    @staticmethod
    def _tail_log(log_path: str | None, *, max_lines: int = 30) -> str:
        if not log_path or not os.path.isfile(log_path):
            return ""
        try:
            with open(log_path, encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            if not lines:
                return ""
            tail = "".join(lines[-max_lines:])
            return f"\n--- tail of {log_path} ---\n{tail}"
        except Exception:
            return ""

    def _start(self, serve_path: str) -> None:
        if self.log_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
            self._log_file = open(self.log_path, "a", encoding="utf-8")
            log_sink = self._log_file
        else:
            log_sink = subprocess.DEVNULL

        env = self._build_subprocess_env()

        cmd = [
            "vllm",
            "serve",
            serve_path,
            "--host",
            "0.0.0.0",
            "--port",
            str(self.port),
            "--tensor-parallel-size",
            str(self.tensor_parallel_size),
            "--max-model-len",
            str(self.max_model_len),
            "--gpu-memory-utilization",
            str(self.gpu_memory_utilization),
            "--enforce-eager",
        ]
        logger.info(
            "Starting managed vLLM: gpu=%s port=%d tp=%d path=%s "
            "VLLM_USE_V1=%s VLLM_USE_FLASHINFER_SAMPLER=%s",
            env.get("CUDA_VISIBLE_DEVICES", "<inherit>"),
            self.port,
            self.tensor_parallel_size,
            serve_path,
            env.get("VLLM_USE_V1"),
            env.get("VLLM_USE_FLASHINFER_SAMPLER"),
        )
        if self.served_model_name:
            cmd.extend(["--served-model-name", self.served_model_name])
        self._proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=log_sink,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def _is_healthy(self) -> bool:
        url = f"{self.base_url}/models"
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                return resp.status == 200
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    def _wait_healthy(self, timeout_s: float | None = None) -> None:
        timeout_s = float(self.startup_timeout_s if timeout_s is None else timeout_s)
        deadline = time.time() + timeout_s
        poll_s = 2.0
        while time.time() < deadline:
            if not self.is_running():
                code = self._proc.returncode if self._proc else "?"
                raise RuntimeError(
                    f"Replay vLLM exited before becoming healthy (code={code}). "
                    f"See log: {self.log_path}"
                    f"{self._tail_log(self.log_path)}",
                )
            if self.is_healthy():
                return
            time.sleep(poll_s)
        raise TimeoutError(
            f"Replay vLLM on port {self.port} did not become healthy within "
            f"{timeout_s}s (log: {self.log_path})",
        )
