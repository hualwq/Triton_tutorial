#!/usr/bin/env python3
"""Report whether this process is ready to launch a Triton CUDA kernel."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys


def run_command(command: list[str]) -> tuple[int, str]:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return 1, str(error)
    output = completed.stdout.strip() or completed.stderr.strip()
    return completed.returncode, output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="return a non-zero exit code unless CUDA can launch kernels",
    )
    args = parser.parse_args()

    try:
        import torch
        import triton
    except ImportError as error:
        print(f"Python packages are incomplete: {error}")
        return 1

    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"PyTorch CUDA runtime: {torch.version.cuda}")
    print(f"Triton: {triton.__version__}")
    print(f"CUDA_VISIBLE_DEVICES: {os.getenv('CUDA_VISIBLE_DEVICES', '<unset>')}")

    cuda_available = torch.cuda.is_available()
    print(f"torch.cuda.is_available(): {cuda_available}")
    if cuda_available:
        for device_index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(device_index)
            print(
                f"GPU {device_index}: {properties.name}, "
                f"compute capability {properties.major}.{properties.minor}"
            )
    else:
        print(
            "CUDA is not usable by this process. A CUDA toolkit alone is insufficient: "
            "the NVIDIA driver and device nodes must also be visible."
        )

    ptxas = shutil.which("ptxas")
    if ptxas is None:
        print("ptxas: not found on PATH")
    else:
        status, output = run_command([ptxas, "--version"])
        print(f"ptxas ({'ok' if status == 0 else 'failed'}): {output.splitlines()[-1] if output else ''}")

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        print("nvidia-smi: not found on PATH")
    else:
        status, output = run_command(
            [
                nvidia_smi,
                "--query-gpu=name,driver_version,compute_cap",
                "--format=csv,noheader",
            ]
        )
        print(f"nvidia-smi ({'ok' if status == 0 else 'failed'}): {output}")

    if args.require_gpu and not cuda_available:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
