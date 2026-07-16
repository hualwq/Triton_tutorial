#!/usr/bin/env python3
"""Small runnable cases for the core Triton language rules used by later examples."""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable

import torch
import triton
import triton.language as tl

from common import require_cuda


def is_interpreter() -> bool:
    return os.getenv("TRITON_INTERPRET", "0") == "1"


def execution_device() -> torch.device:
    # The interpreter is useful for syntax/correctness study, but it skips the
    # TTIR -> cubin compiler pipeline and is not a performance measurement.
    return torch.device("cpu") if is_interpreter() else require_cuda()


# 先理解 Triton 的执行模型：triton的抽象层级位于cuda和pytorch之间

#   Python 代码
#       ↓  @triton.jit 编译
#   Triton Kernel
#       ↓  自动调度
#   GPU 上的多个 Program（程序）
#       ↓  每个 Program 处理一个数据块（Tile）
#   CUDA 线程块（Thread Block）

#   写的代码会被复制多份并行执行，每份叫做一个program


# triton中的一个 jit 映射到一个block，triton隐藏了 Thread
@triton.jit
def masked_affine_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # 取当前的program在grid中的编号
    program = tl.program_id(axis=0)
    # 生成的是当前 program 内的元素偏移，是一个向量（是抽象的数据偏移，不是线程位置）
    offsets = program * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    # 从全局内存加载数据， 最后一个program可能处理不满一个完整的 BLOCK_SIZE, 过滤掉无效位置
    values = tl.load(input_ptr + offsets, mask=mask, other=0.0)
    tl.store(output_ptr + offsets, values * 2.0 + 1.0, mask=mask)


# trigon.jit 修饰的不是一个function，而是一个JIT对象，使用[]操作符的意义就是调用对象的__getitem__方法
@triton.jit
def constexpr_branch_kernel(
    input_ptr,
    output_ptr,
    n_elements,
    APPLY_RELU: tl.constexpr, # 编译器常量
    BLOCK_SIZE: tl.constexpr,
):
    program = tl.program_id(axis=0)
    offsets = program * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    values = tl.load(input_ptr + offsets, mask=mask, other=0.0)
    if APPLY_RELU:
        values = tl.maximum(values, 0.0)
    else:
        values = -values
    tl.store(output_ptr + offsets, values, mask=mask)


@triton.jit
def where_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    program = tl.program_id(axis=0)
    offsets = program * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    values = tl.load(input_ptr + offsets, mask=mask, other=0.0)
    # tl.where 表示的是逐元素选择，相当于并行的 if-else，if则执行前者，else执行后者
    result = tl.where(values >= 0.0, values, values * 0.1)
    tl.store(output_ptr + offsets, result, mask=mask)


@triton.jit
def row_sum_kernel(input_ptr, output_ptr, n_cols, BLOCK_SIZE: tl.constexpr):

    row = tl.program_id(axis=0)
    # 怎么理解offset？tl.arange 返回的本来就是向量，这里举个例子，假设 BLOCK_SIZE=16，grid有三个program
    # program = 0: offsets = [ 0,  1, ..., 15]
    # program = 1: offsets = [16, 17, ..., 31]
    # program = 2: offsets = [32, 33, ..., 47]
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    # 这里的 values 是一个一维向量，这样就能理解为什么下面的 sum-axis=0了
    # tl.load（ptr）返回的形状和ptr的形状是一致的，这里的 tl.arange 返回的是一个向量，所以values是一个向量
    # 怎么理解对向量的广播？ input_ptr（标量） + row * n_cols + offsets（向量）
    #   会把标量指针按逻辑广播成与 offsets 同形状，然后逐元素加：
    # [
    #     &input[0] + 16,
    #     &input[0] + 17,
    #     ...
    #     &input[0] + 31,
    # ]
    # =
    # [
    #     &input[16],
    #     &input[17],
    #     ...
    #     &input[31],
    # ]
    values = tl.load(input_ptr + row * n_cols + offsets, mask=mask, other=0.0)
    tl.store(output_ptr + row, tl.sum(values, axis=0))



@triton.jit
def add_2d_tile_kernel(
    lhs_ptr,
    rhs_ptr,
    output_ptr,
    n_rows,
    n_cols,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    # 这里对应的是blockIdx.y
    tile_row = tl.program_id(axis=0)
    # 对应blockIdx.x
    tile_col = tl.program_id(axis=1)
    # 对应 cuda中 “一个block中所有threadIdx的集合”
    rows = tile_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tile_col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    # 一次性算出来这个program 要处理的所有元素的偏移（一个矩阵）, [:, Node]这个操作是对一维向量（例如形状是(3,)）,转成一个二维的矩阵，例如(3,1)
    offsets = rows[:, None] * n_cols + cols[None, :]
    mask = (rows[:, None] < n_rows) & (cols[None, :] < n_cols)
    lhs = tl.load(lhs_ptr + offsets, mask=mask, other=0.0)
    rhs = tl.load(rhs_ptr + offsets, mask=mask, other=0.0)
    tl.store(output_ptr + offsets, lhs + rhs, mask=mask)


def run_masked_affine(device: torch.device) -> None:
    x = torch.arange(37, device=device, dtype=torch.float32) - 20.0
    output = torch.empty_like(x)
    # 可以将 masked_affine_kernel[grid] 理解成返回一个函数
    grid = lambda meta: (triton.cdiv(x.numel(), meta["BLOCK_SIZE"]),)
    masked_affine_kernel[grid](x, output, x.numel(), BLOCK_SIZE=16)
    torch.testing.assert_close(output, x * 2.0 + 1.0)


def run_constexpr_branch(device: torch.device) -> None:
    x = torch.linspace(-2.0, 2.0, 37, device=device)
    grid = lambda meta: (triton.cdiv(x.numel(), meta["BLOCK_SIZE"]),)
    relu_output = torch.empty_like(x)
    negate_output = torch.empty_like(x)
    constexpr_branch_kernel[grid](x, relu_output, x.numel(), APPLY_RELU=True, BLOCK_SIZE=16)
    constexpr_branch_kernel[grid](x, negate_output, x.numel(), APPLY_RELU=False, BLOCK_SIZE=16)
    torch.testing.assert_close(relu_output, torch.relu(x))
    torch.testing.assert_close(negate_output, -x)


def run_where(device: torch.device) -> None:
    x = torch.linspace(-2.0, 2.0, 37, device=device)
    output = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(x.numel(), meta["BLOCK_SIZE"]),)
    where_kernel[grid](x, output, x.numel(), BLOCK_SIZE=16)
    torch.testing.assert_close(output, torch.where(x >= 0.0, x, x * 0.1))


def run_reduction(device: torch.device) -> None:
    x = torch.arange(35, device=device, dtype=torch.float32).reshape(5, 7)
    output = torch.empty((x.shape[0],), device=device, dtype=x.dtype)
    row_sum_kernel[(x.shape[0],)](x, output, x.shape[1], BLOCK_SIZE=8)
    torch.testing.assert_close(output, x.sum(dim=1))


def run_2d_tile(device: torch.device) -> None:
    lhs = torch.arange(35, device=device, dtype=torch.float32).reshape(5, 7)
    rhs = torch.full_like(lhs, 3.0)
    output = torch.empty_like(lhs)
    grid = lambda meta: (
        triton.cdiv(lhs.shape[0], meta["BLOCK_ROWS"]),
        triton.cdiv(lhs.shape[1], meta["BLOCK_COLS"]),
    )
    add_2d_tile_kernel[grid](
        lhs,
        rhs,
        output,
        lhs.shape[0],
        lhs.shape[1],
        BLOCK_ROWS=4,
        BLOCK_COLS=8,
    )
    torch.testing.assert_close(output, lhs + rhs)


CASES: dict[str, tuple[str, Callable[[torch.device], None]]] = {
    "mask": ("program_id + arange + masked load/store", run_masked_affine),
    "constexpr": ("compile-time branch selected by tl.constexpr", run_constexpr_branch),
    "where": ("elementwise dataflow selection with tl.where", run_where),
    "reduction": ("one program per row with tl.sum", run_reduction),
    "tile2d": ("two-dimensional program grid and pointer tile", run_2d_tile),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", *CASES), default="all")
    parser.add_argument("--dry-run", action="store_true", help="list cases without allocating or launching")
    args = parser.parse_args()

    selected = CASES.items() if args.case == "all" else ((args.case, CASES[args.case]),)
    if args.dry_run:
        for name, (description, _) in selected:
            print(f"{name:10} {description}")
        return

    device = execution_device()
    mode = "TRITON_INTERPRET" if is_interpreter() else "CUDA"
    for name, (description, run_case) in selected:
        run_case(device)
        print(f"verified {name}: {description} ({mode}, {device})")


if __name__ == "__main__":
    main()
