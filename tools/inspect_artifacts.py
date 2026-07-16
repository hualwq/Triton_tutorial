#!/usr/bin/env python3
"""List and display IR artifacts emitted by TRITON_KERNEL_DUMP=1."""

from __future__ import annotations

import argparse
from pathlib import Path


STAGES = ("ttir", "ttgir", "llir", "ptx", "cubin", "json")
TEXT_STAGES = {"ttir", "ttgir", "llir", "ptx", "json"}


def find_artifacts(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix[1:] in STAGES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump_dir", type=Path, help="value used for TRITON_DUMP_DIR")
    parser.add_argument("--show", choices=STAGES, help="print the first matching text artifact for this stage")
    parser.add_argument("--lines", type=int, default=80, help="number of lines to print with --show")
    args = parser.parse_args()

    if not args.dump_dir.is_dir():
        raise SystemExit(f"No dump directory: {args.dump_dir}")

    artifacts = find_artifacts(args.dump_dir)
    if not artifacts:
        raise SystemExit(
            "No Triton artifacts found. Re-run through tools/run_with_dump.sh on a CUDA-visible machine."
        )

    print(f"Dump root: {args.dump_dir.resolve()}")
    for artifact in artifacts:
        relative = artifact.relative_to(args.dump_dir)
        print(f"{artifact.suffix[1:]:5} {artifact.stat().st_size:10d} B  {relative}")

    if args.show is None:
        return
    matches = [artifact for artifact in artifacts if artifact.suffix == f".{args.show}"]
    if not matches:
        raise SystemExit(f"No .{args.show} artifact was found.")
    if args.show not in TEXT_STAGES:
        raise SystemExit(f".{args.show} is binary; inspect it with cuobjdump or nvdisasm.")

    selected = matches[0]
    print(f"\n--- {selected.relative_to(args.dump_dir)} (first {args.lines} lines) ---")
    for line in selected.read_text(errors="replace").splitlines()[: args.lines]:
        print(line)


if __name__ == "__main__":
    main()
