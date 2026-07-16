#!/usr/bin/env python3
"""Compile vector_add for an explicit NVIDIA target without initializing CUDA."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_vector_add_module():
    examples_dir = ROOT / "examples"
    sys.path.insert(0, str(examples_dir))
    path = examples_dir / "01_vector_add.py"
    spec = importlib.util.spec_from_file_location("triton_vector_add_example", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", type=int, default=89, help="NVIDIA compute capability, for example 89 for RTX 4090")
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--num-warps", type=int, default=4)
    parser.add_argument("--dump-dir", type=Path, default=ROOT / "artifacts" / "offline-dump")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "artifacts" / "offline-cache")
    args = parser.parse_args()

    if args.block_size <= 0 or args.block_size & (args.block_size - 1):
        raise SystemExit("--block-size must be a positive power of two")

    args.dump_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    # These are read by compiler.compile. They are intentionally local so an
    # offline experiment cannot pollute the user's normal Triton cache.
    os.environ["TRITON_DUMP_DIR"] = str(args.dump_dir)
    os.environ["TRITON_CACHE_DIR"] = str(args.cache_dir)
    os.environ["TRITON_KERNEL_DUMP"] = "1"
    os.environ["TRITON_ALWAYS_COMPILE"] = "1"

    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    module = load_vector_add_module()
    source = ASTSource(
        module.vector_add_kernel,
        signature={
            "x_ptr": "*fp32",
            "y_ptr": "*fp32",
            "output_ptr": "*fp32",
            "n_elements": "i32",
        },
        constants={"BLOCK_SIZE": args.block_size},
    )
    target = GPUTarget("cuda", args.arch, 32)
    kernel = triton_compile(source, target=target, options={"num_warps": args.num_warps})

    print(f"Compiled vector_add_kernel for sm_{args.arch} without CUDA driver initialization.")
    print(f"Stages: {', '.join(sorted(kernel.asm))}")
    print(f"Dump root: {args.dump_dir.resolve()}")
    print(
        "Inspect with: "
        f"{sys.executable} {ROOT / 'tools' / 'inspect_artifacts.py'} {args.dump_dir} --show ttgir"
    )


if __name__ == "__main__":
    main()
