#!/usr/bin/env python3
"""Locate the Triton 3.2 compiler entry points installed in the active environment."""

from __future__ import annotations

from pathlib import Path

import triton


MARKERS = (
    ("JIT launch and specialization", "runtime/jit.py", "def run(self, *args, grid, warmup, **kwargs):"),
    ("AST source to TTIR", "compiler/compiler.py", "class ASTSource:"),
    ("Compile driver and cache", "compiler/compiler.py", "def compile(src, target=None, options=None):"),
    ("NVIDIA backend stage registry", "backends/nvidia/compiler.py", "def add_stages(self, stages, options):"),
    ("TTIR optimization", "backends/nvidia/compiler.py", "def make_ttir(mod, metadata, opt):"),
    ("TTIR to TTGIR", "backends/nvidia/compiler.py", "def make_ttgir(mod, metadata, opt, capability):"),
    ("TTGIR to LLVM IR", "backends/nvidia/compiler.py", "def make_llir(src, metadata, options, capability):"),
    ("LLVM IR to PTX", "backends/nvidia/compiler.py", "def make_ptx(src, metadata, opt, capability):"),
    ("PTX to cubin", "backends/nvidia/compiler.py", "def make_cubin(src, metadata, opt, capability):"),
)


def line_number(path: Path, marker: str) -> int | None:
    for number, line in enumerate(path.read_text(errors="replace").splitlines(), start=1):
        if marker in line:
            return number
    return None


def main() -> None:
    root = Path(triton.__file__).resolve().parent
    print(f"Triton {triton.__version__}: {root}")
    for label, relative_path, marker in MARKERS:
        path = root / relative_path
        number = line_number(path, marker)
        location = f"{path}:{number}" if number is not None else f"{path} (marker not found)"
        print(f"{label}: {location}")


if __name__ == "__main__":
    main()
