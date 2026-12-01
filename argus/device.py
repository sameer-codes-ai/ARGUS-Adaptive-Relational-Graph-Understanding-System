"""
Unified accelerator & CPU runtime helpers for ARGUS.

Supports CUDA GPUs, Intel Arc / oneAPI XPU GPUs (native PyTorch ``torch.xpu``),
and physical-core-tuned CPU execution.
"""

from __future__ import annotations

import contextlib
import os
from typing import Optional, Union

import torch

DeviceLike = Union[str, torch.device]


def xpu_is_available() -> bool:
    """Return True if PyTorch XPU (Intel Arc / Data Center GPU) is available."""
    return hasattr(torch, "xpu") and bool(torch.xpu.is_available())


def device_type_of(device: DeviceLike) -> str:
    """Return canonical device type ('cuda', 'xpu', or 'cpu')."""
    if isinstance(device, torch.device):
        return device.type
    try:
        return torch.device(str(device)).type
    except RuntimeError as exc:
        raise ValueError(f"Unsupported device '{device}'. Expected 'auto', 'cuda', 'xpu', or 'cpu'.") from exc


def select_device(requested: Optional[str] = "auto") -> str:
    """
    Resolve compute device string.

    Priority when ``requested`` is ``"auto"`` or ``None``:
      1. ``cuda`` (NVIDIA GPU)
      2. ``xpu``  (Intel Arc / oneAPI GPU)
      3. ``cpu``
    """
    req = (requested or "auto").strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if xpu_is_available():
            return "xpu"
        return "cpu"

    dtype = device_type_of(req)
    if dtype == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested device 'cuda', but CUDA is not available in this PyTorch build.")
    if dtype == "xpu" and not xpu_is_available():
        raise RuntimeError(
            "Requested device 'xpu', but Intel XPU is not available. "
            "Install PyTorch XPU: pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu"
        )
    if dtype not in ("cuda", "xpu", "cpu"):
        raise ValueError(f"Unsupported device '{requested}'. Expected 'auto', 'cuda', 'xpu', or 'cpu'.")
    return req


def synchronize_device(device: DeviceLike) -> None:
    """Synchronize asynchronous accelerator kernels for accurate timing."""
    dtype = device_type_of(device)
    if dtype == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif dtype == "xpu" and xpu_is_available():
        torch.xpu.synchronize()


def device_display_name(device: DeviceLike) -> str:
    """Return human-readable hardware label for logs."""
    dtype = device_type_of(device)
    if dtype == "cuda" and torch.cuda.is_available():
        return f"CUDA ({torch.cuda.get_device_name(0)})"
    if dtype == "xpu" and xpu_is_available():
        return f"XPU ({torch.xpu.get_device_name(0)})"
    return f"CPU ({torch.get_num_threads()} threads)"


def supports_pin_memory(device: DeviceLike) -> bool:
    """Return True if DataLoader pinned host memory benefits this device."""
    return device_type_of(device) in ("cuda", "xpu")


def default_amp_dtype(device: DeviceLike) -> Optional[torch.dtype]:
    """
    Return the recommended mixed-precision dtype for ``device``, or ``None``
    when FP32 should be used (CPU avoids slow software-emulated BF16 on
    consumer laptops without AVX-512 BF16).
    """
    dtype = device_type_of(device)
    if dtype == "cuda":
        return torch.float16
    if dtype == "xpu":
        return torch.bfloat16
    return None


def amp_context(
    device: DeviceLike,
    enabled: bool = True,
    dtype: Optional[torch.dtype] = None,
):
    """Return an autocast context manager appropriate for CUDA, XPU, or CPU."""
    dev_type = device_type_of(device)
    if not enabled or dev_type == "cpu":
        return contextlib.nullcontext()
    target_dtype = dtype or default_amp_dtype(dev_type)
    if target_dtype is None:
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type=dev_type, dtype=target_dtype, enabled=True)


def make_grad_scaler(
    device: DeviceLike,
    enabled: bool = True,
    amp_dtype: Optional[torch.dtype] = None,
) -> Optional[torch.amp.GradScaler]:
    """
    Create a GradScaler only when running float16 AMP on CUDA or XPU.
    BFloat16 and FP32 do not require gradient scaling.
    """
    dev_type = device_type_of(device)
    if not enabled or dev_type not in ("cuda", "xpu"):
        return None
    target_dtype = amp_dtype or default_amp_dtype(dev_type)
    if target_dtype != torch.float16:
        return None
    return torch.amp.GradScaler(dev_type, enabled=True)


def is_any_autocast_enabled() -> bool:
    """Check whether torch autocast is active on CUDA, XPU, or CPU."""
    if torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu"):
        return True
    if xpu_is_available():
        try:
            return bool(torch.is_autocast_enabled("xpu"))
        except Exception:
            return False
    return False


def configure_cpu_threads(num_threads: Optional[int] = None) -> int:
    """
    Configure PyTorch intra-op CPU threads.

    When ``num_threads`` is omitted, prefers the physical core count (via
    ``psutil`` when installed) to avoid hyperthread contention on hybrid
    Intel Core Ultra CPUs.
    """
    if num_threads is not None and num_threads > 0:
        torch.set_num_threads(int(num_threads))
        return torch.get_num_threads()

    physical = None
    try:
        import psutil
        physical = psutil.cpu_count(logical=False)
    except Exception:
        physical = None

    if physical and physical > 0:
        torch.set_num_threads(int(physical))
    else:
        logical = os.cpu_count() or 4
        torch.set_num_threads(max(1, min(logical, torch.get_num_threads())))
    return torch.get_num_threads()
