"""CPU device guard."""

from __future__ import annotations

import torch


def resolve_device(name: str) -> torch.device:
    """Resolve ``cpu``, ``cuda``, or ``auto``.

    ``auto`` uses CUDA when this PyTorch build can see a GPU and otherwise
    stays on CPU. ``cuda`` is refused when no GPU is visible, instead of
    falling through silently.
    """
    if name == "cpu":
        return torch.device("cpu")
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "runtime.device is 'cuda' but CUDA is not available in this PyTorch build. "
                "Use 'cpu' or 'auto'."
            )
        return torch.device("cuda")
    raise RuntimeError(f"Unknown device {name!r}. Use 'cpu', 'cuda', or 'auto'.")
