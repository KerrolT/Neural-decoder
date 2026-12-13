"""Device selection, with AMD ROCm in mind.

On a ROCm build of PyTorch an AMD card reports itself through the CUDA
API, so ``torch.cuda.is_available()`` is True and ``device="cuda"`` is the
correct string for a Radeon GPU. That is confusing enough to be worth a
module: :func:`describe` prints what was actually picked, so a silent fall
back to CPU never goes unnoticed during a long run.
"""

from __future__ import annotations

__all__ = ["pick_device", "describe", "seed_everything"]


def pick_device(prefer: str = "auto") -> str:
    """Return a torch device string.

    Parameters
    ----------
    prefer:
        ``"auto"`` picks the best available, otherwise the string is
        returned as given so a run can be forced onto the CPU.
    """
    import torch

    if prefer != "auto":
        return prefer
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def describe(device: str) -> str:
    """One line naming the hardware actually in use."""
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        backend = "ROCm" if getattr(torch.version, "hip", None) else "CUDA"
        return f"{name} ({total:.1f} GiB, {backend} via torch {torch.__version__})"
    if device == "mps":
        return f"Apple GPU (MPS, torch {torch.__version__})"

    import os

    return f"CPU ({os.cpu_count()} threads, torch {torch.__version__})"


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch.

    Note that this does not make GPU training bit-for-bit reproducible;
    that needs deterministic kernels and costs speed. It is enough to make
    runs comparable, which is what matters when ranking decoders.
    """
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
