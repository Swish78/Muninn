#!/usr/bin/env bash
set -euo pipefail

# Build both binaries once so policy switches are fast.
cargo build --release -p muninn-mock -p muninn

MOCK_BIN="./target/release/muninn-mock"
MUNINN_BIN="./target/release/muninn"
PARALLEL="${PARALLEL:-1}"
REQUESTS="${REQUESTS:-60}"

cleanup() {
  if [[ -n "${MUNINN_PID:-}" ]]; then kill "$MUNINN_PID" 2>/dev/null || true; fi
  for pid in "${MOCK_PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT

send_request() {
  local i="$1"
  local idx=$(( (i - 1) % 3 ))
  local sys="System prompt profile ${idx}. You are a careful assistant that answers clearly, cites concrete details from the provided instructions, avoids speculation, formats code blocks accurately, and keeps replies concise and structured. Profile marker ${idx} repeats to exceed chunk size comfortably."
  local payload
  payload=$(printf '{"model":"demo","messages":[{"role":"system","content":"%s"},{"role":"user","content":"Question number %s"}]}' "$sys" "$i")
  curl -sf -o /dev/null -X POST http://127.0.0.1:9000/v1/chat/completions \
    -H "Content-Type: application/json" -d "$payload"
}

for policy in round-robin least-loaded prefix-aware; do
  echo ""
  echo "=== Policy: $policy (requests=$REQUESTS, parallel=$PARALLEL) ==="
  MOCK_PIDS=()
  for i in 1 2 3; do
    port=$((8000 + i))
    "$MOCK_BIN" --name "mock-$i" --listen "127.0.0.1:$port" \
      --chunk-bytes 64 --prefill-ms-per-chunk 2 --decode-tokens 4 --decode-ms-per-token 2 \
      >/dev/null 2>&1 &
    MOCK_PIDS+=("$!")
  done

  "$MUNINN_BIN" \
    --policy "$policy" \
    --listen 127.0.0.1:9000 \
    --worker http://127.0.0.1:8001 \
    --worker http://127.0.0.1:8002 \
    --worker http://127.0.0.1:8003 \
    >/dev/null 2>&1 &
  MUNINN_PID="$!"

  sleep 0.5

  active=0
  for i in $(seq 1 "$REQUESTS"); do
    send_request "$i" &
    active=$((active + 1))
    if (( active >= PARALLEL )); then
      wait
      active=0
    fi
  done
  wait

  for i in 1 2 3; do
    port=$((8000 + i))
    echo "  mock-$i stats: $(curl -sf "http://127.0.0.1:$port/stats")"
  done

  kill "$MUNINN_PID" 2>/dev/null || true
  wait "$MUNINN_PID" 2>/dev/null || true
  unset MUNINN_PID
  for pid in "${MOCK_PIDS[@]}"; do
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
done
