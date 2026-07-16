"""Small shared helpers for the GPU examples."""

from __future__ import annotations

import torch


def require_cuda() -> torch.device:
    """Return the CUDA device or explain why Triton kernels cannot launch."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable to this Python process. Triton does not fall back to CPU.\n"
            "Run `python Triton-example/examples/00_environment.py` first.\n"
            "For a container or remote session, make sure `/dev/nvidia0` and the NVIDIA "
            "driver are exposed to the process."
        )
    return torch.device("cuda")


def require_contiguous(*tensors: torch.Tensor) -> None:
    """Keep pointer arithmetic in the teaching kernels intentionally simple."""
    if not all(tensor.is_contiguous() for tensor in tensors):
        raise ValueError("These teaching kernels assume contiguous row-major tensors.")
