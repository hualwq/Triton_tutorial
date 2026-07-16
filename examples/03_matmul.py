#!/usr/bin/env python3
"""A compact tiled fp16 matmul showing tl.dot and two-dimensional program IDs."""

from __future__ import annotations

import argparse

import torch
import triton
import triton.language as tl

from common import require_cuda, require_contiguous


@triton.jit
def matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    offsets_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offsets_m[:, None] * K + offsets_k[None, :]
    b_ptrs = b_ptr + offsets_k[:, None] * N + offsets_n[None, :]
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(
            a_ptrs,
            mask=(offsets_m[:, None] < M) & (offsets_k[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            b_ptrs,
            mask=(offsets_k[:, None] < K) & (offsets_n[None, :] < N),
            other=0.0,
        )
        accumulator += tl.dot(a, b)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * N
        offsets_k += BLOCK_K

    c_ptrs = c_ptr + offsets_m[:, None] * N + offsets_n[None, :]
    tl.store(c_ptrs, accumulator.to(tl.float16), mask=(offsets_m[:, None] < M) & (offsets_n[None, :] < N))


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Multiply contiguous fp16 matrices with one 32x32 output tile per program."""
    require_cuda()
    require_contiguous(a, b)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("matmul expects two matrices.")
    if a.dtype != torch.float16 or b.dtype != torch.float16:
        raise ValueError("This teaching kernel uses fp16 inputs so tl.dot can use tensor cores.")
    if a.shape[1] != b.shape[0] or a.device != b.device:
        raise ValueError("Matrix shapes and CUDA devices are incompatible.")

    M, K = a.shape
    _, N = b.shape
    output = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_M"]),
        triton.cdiv(N, meta["BLOCK_N"]),
    )
    matmul_kernel[grid](
        a,
        b,
        output,
        M,
        N,
        K,
        BLOCK_M=32,
        BLOCK_N=32,
        BLOCK_K=32,
        num_warps=4,
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=128)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--k", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="show the launch design without using CUDA")
    args = parser.parse_args()

    if args.dry_run:
        print("Kernel: one program owns a 32x32 output tile and accumulates over K in blocks of 32.")
        print(f"Grid: ({triton.cdiv(args.m, 32)}, {triton.cdiv(args.n, 32)}), num_warps=4")
        print("tl.dot is the operation to watch in TTGIR and PTX.")
        return

    device = require_cuda()
    torch.manual_seed(args.seed)
    a = torch.randn((args.m, args.k), device=device, dtype=torch.float16)
    b = torch.randn((args.k, args.n), device=device, dtype=torch.float16)
    actual = matmul(a, b)
    expected = a @ b
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
    print(f"verified fp16 matmul: ({args.m}, {args.k}) x ({args.k}, {args.n}), device={device}")


if __name__ == "__main__":
    main()
