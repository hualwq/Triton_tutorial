#!/usr/bin/env python3
"""The smallest useful Triton kernel: one program processes one vector block."""

from __future__ import annotations

import argparse

import torch
import triton
import triton.language as tl

from common import require_cuda, require_contiguous


@triton.jit
def vector_add_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    program_id = tl.program_id(axis=0)
    offsets = program_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    tl.store(output_ptr + offsets, x + y, mask=mask)


def vector_add(x: torch.Tensor, y: torch.Tensor, block_size: int = 256) -> torch.Tensor:
    """Launch vector_add_kernel and return x + y."""
    require_cuda()
    require_contiguous(x, y)
    if x.shape != y.shape or x.dtype != y.dtype or x.device != y.device:
        raise ValueError("x and y must have the same shape, dtype, and CUDA device.")
    if x.ndim != 1:
        raise ValueError("This first example intentionally accepts one-dimensional tensors only.")
    if block_size <= 0 or block_size & (block_size - 1):
        raise ValueError("BLOCK_SIZE must be a positive power of two.")

    output = torch.empty_like(x)
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    vector_add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=block_size)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=131071, help="number of elements")
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="show the launch design without using CUDA")
    args = parser.parse_args()

    if args.dry_run:
        print("Kernel: one Triton program handles BLOCK_SIZE adjacent elements.")
        print(f"Grid for n={args.n}, BLOCK_SIZE={args.block_size}: ({triton.cdiv(args.n, args.block_size)},)")
        print("The mask makes the final partial block safe.")
        return

    device = require_cuda()
    torch.manual_seed(args.seed)
    x = torch.randn((args.n,), device=device, dtype=torch.float32)
    y = torch.randn((args.n,), device=device, dtype=torch.float32)
    actual = vector_add(x, y, block_size=args.block_size)
    expected = x + y
    torch.testing.assert_close(actual, expected)
    print(f"verified vector add: n={args.n}, BLOCK_SIZE={args.block_size}, device={device}")


if __name__ == "__main__":
    main()
