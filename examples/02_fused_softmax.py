#!/usr/bin/env python3
"""A row-wise fused softmax: load, reduction, exp, normalization, and store."""

from __future__ import annotations

import argparse

import torch
import triton
import triton.language as tl

from common import require_cuda, require_contiguous


@triton.jit
def fused_softmax_kernel(
    input_ptr,
    output_ptr,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(axis=0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    row_ptr = input_ptr + row * n_cols + offsets
    values = tl.load(row_ptr, mask=mask, other=-float("inf"))
    values = values - tl.max(values, axis=0)
    numerators = tl.exp(values)
    denominators = tl.sum(numerators, axis=0)
    tl.store(output_ptr + row * n_cols + offsets, numerators / denominators, mask=mask)


def fused_softmax(x: torch.Tensor) -> torch.Tensor:
    """Compute softmax over dim=1 with one Triton program per row."""
    require_cuda()
    require_contiguous(x)
    if x.ndim != 2:
        raise ValueError("fused_softmax expects a two-dimensional tensor.")
    if x.dtype not in (torch.float16, torch.float32, torch.bfloat16):
        raise ValueError("Use a floating-point input tensor.")

    n_rows, n_cols = x.shape
    block_size = triton.next_power_of_2(n_cols)
    if block_size > 65536:
        raise ValueError("This educational one-program-per-row kernel supports at most 65536 columns.")

    output = torch.empty_like(x)
    fused_softmax_kernel[(n_rows,)](x, output, n_cols, BLOCK_SIZE=block_size)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--cols", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="show the launch design without using CUDA")
    args = parser.parse_args()

    if args.dry_run:
        block_size = triton.next_power_of_2(args.cols)
        print("Kernel: one Triton program reduces and normalizes one row.")
        print(f"Grid: ({args.rows},), BLOCK_SIZE={block_size}")
        print("Masked lanes contribute -inf before max reduction and are not stored.")
        return

    device = require_cuda()
    torch.manual_seed(args.seed)
    x = torch.randn((args.rows, args.cols), device=device, dtype=torch.float32)
    actual = fused_softmax(x)
    expected = torch.softmax(x, dim=1)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    print(f"verified fused softmax: shape={tuple(x.shape)}, device={device}")


if __name__ == "__main__":
    main()
