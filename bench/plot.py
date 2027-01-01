#!/usr/bin/env python3
"""Summarize and plot TTFT percentiles from `run_bench.py` JSONL outputs."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load_results(path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    return df[df["status"] == 200].dropna(subset=["ttft_ms"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot TTFT comparison across policies")
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Pairs formatted as LABEL=PATH (e.g. prefix-aware=results/pa.jsonl)",
    )
    parser.add_argument("--out", type=Path, default=Path("bench/ttft_comparison.png"))
    args = parser.parse_args()

    summary_rows = []
    for item in args.inputs:
        label, raw_path = item.split("=", 1)
        df = load_results(Path(raw_path))
        summary_rows.append(
            {
                "policy": label,
                "p50": df["ttft_ms"].quantile(0.50),
                "p95": df["ttft_ms"].quantile(0.95),
                "p99": df["ttft_ms"].quantile(0.99),
                "requests": len(df),
            }
        )

    summary = pd.DataFrame(summary_rows)
    print(summary.to_string(index=False))

    ax = summary.set_index("policy")[["p50", "p95", "p99"]].plot(kind="bar")
    ax.set_ylabel("TTFT (ms)")
    ax.set_title("TTFT Percentiles by Routing Policy")
    ax.figure.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(args.out, dpi=150)
    print(f"Saved plot to {args.out}")


if __name__ == "__main__":
    main()
