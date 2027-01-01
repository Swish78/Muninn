#!/usr/bin/env python3
"""Generate benchmark traces via `huginn gen` for consistent cross-checking."""

import argparse
import subprocess
from pathlib import Path

WORKLOADS = ["shared-system", "multi-turn", "agent", "unique"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark JSONL traces")
    parser.add_argument("--out-dir", type=Path, default=Path("bench/traces"))
    parser.add_argument("--requests", type=int, default=400)
    parser.add_argument("--rate", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for kind in WORKLOADS:
        out_path = args.out_dir / f"{kind}.jsonl"
        cmd = [
            "cargo",
            "run",
            "--release",
            "-q",
            "-p",
            "huginn",
            "--",
            "gen",
            "--kind",
            kind,
            "--requests",
            str(args.requests),
            "--rate",
            str(args.rate),
            "--seed",
            str(args.seed),
            "--out",
            str(out_path),
        ]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
