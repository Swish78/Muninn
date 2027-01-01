# Benchmarking Guide

No real-GPU benchmark numbers are published yet. This document describes the reproducible procedure to compare `round-robin`, `least-loaded`, and `prefix-aware` on both mock workers and real vLLM instances.

## 1. Local smoke test (no GPUs)

```bash
bash scripts/demo.sh
PARALLEL=8 bash scripts/demo.sh
```

Verify that `prefix-aware` achieves a substantially higher `chunk_hits / chunk_queries` ratio than `round-robin` and `least-loaded` across the 3 mock workers' `/stats` endpoints.

## 2. Offline ranking with Huginn

```bash
python3 bench/gen_traces.py --out-dir bench/traces --requests 400 --rate 8 --seed 42
for w in shared-system multi-turn agent unique; do
  echo "=== $w ==="
  cargo run --release -q -p huginn -- run --trace "bench/traces/${w}.jsonl" --workers 4
done
```

> Huginn latency columns are **relative model units**, not predicted real-GPU latencies. Use Huginn to rank policies and explore `--load-weight` / `--seed-fraction`, then confirm on real workers.

## 3. Real vLLM workers

Requires Python packages: `httpx`, `pandas`, `matplotlib`, and `vllm` on the GPU machines.

```bash
# On GPU host (or run each worker on its own VM):
MODEL=Qwen/Qwen3-1.7B WORKERS=2 bash bench/run_workers.sh

# Run Muninn against the workers, once per policy:
muninn --policy prefix-aware --worker http://127.0.0.1:8001 --worker http://127.0.0.1:8002

# Replay a trace and collect raw TTFT/E2E latencies:
python3 bench/run_bench.py --trace bench/traces/shared-system.jsonl \
  --model Qwen/Qwen3-1.7B --out bench/results/shared_prefix_aware.jsonl

# Summarize and plot:
python3 bench/plot.py \
  round-robin=bench/results/shared_rr.jsonl \
  least-loaded=bench/results/shared_ll.jsonl \
  prefix-aware=bench/results/shared_pa.jsonl
```

## Honesty rules

- Always include the `unique` no-sharing control workload.
- Report where `prefix-aware` loses (e.g., high load skew or cold unique traffic).
- Publish raw JSONL results, hardware specs, model name, seed, and exact CLI flags alongside any chart.
- Cross-check against vLLM's own serving benchmark script when validating throughput numbers.
