#!/usr/bin/env bash
set -euo pipefail

# Start N local vLLM workers with prefix caching enabled.
# Example: MODEL=Qwen/Qwen3-1.7B WORKERS=2 bash bench/run_workers.sh

MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
WORKERS="${WORKERS:-2}"
BASE_PORT="${BASE_PORT:-8001}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT

for i in $(seq 0 $((WORKERS - 1))); do
  port=$((BASE_PORT + i))
  echo "Starting vLLM worker $i on GPU $i, port $port..."
  CUDA_VISIBLE_DEVICES="$i" vllm serve "$MODEL" \
    --port "$port" \
    --enable-prefix-caching \
    $EXTRA_ARGS \
    >"bench_worker_${i}.log" 2>&1 &
  PIDS+=("$!")
done

echo "Waiting for workers to exit (Ctrl-C to stop all)..."
wait
