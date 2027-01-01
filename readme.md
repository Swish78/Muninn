# Muninn

**A single-binary, prefix-aware router for vLLM workers. Point it at your instances and stop recomputing the same prompts.**

> **Status: design stage.** The architecture, policies and CLI below describe the target for v0.1.

---

## The name

In Norse myth, Odin's two ravens fly out each day and return with news of the world. **Muninn** (memory) is the router: it remembers which worker holds which prefix and sends each request back to it. **Huginn** (thought) is the replay tool: it reasons about routing policies offline, before you commit them to real GPUs.

## Why

When you run more than one vLLM instance, a round-robin or least-connections load balancer scatters requests that share a prefix (system prompt, chat history, tool definitions) across workers. Each worker's prefix cache then misses, and the same prefill is computed again and again. That costs time-to-first-token and throughput.

Routing a request to the worker that already holds its prefix fixes this. Several projects do it today, but most assume infrastructure you may not have: Kubernetes and a gateway, an etcd cluster, or a specific engine. Muninn targets the simple case:

```
muninn --worker http://gpu1:8000 --worker http://gpu2:8000 --worker http://gpu3:8000
```

No Kubernetes, no etcd, no sidecars, no changes to vLLM or to the model.

## What it does

- **OpenAI-compatible proxy** for `/v1/chat/completions` and `/v1/completions`, with streaming passthrough.
- **Prefix-aware routing:** sends a request to the worker most likely to hold its prefix in cache.
- **Load-aware scoring:** locality is traded off against queue depth, so one hot prefix does not melt one GPU.
- **Affinity breaking and prefix seeding:** when the warm worker is too busy, requests spill to another worker, which then becomes warm too.
- **Two cache views:**
  - *Approximate* (default): the router infers cache contents from its own routing history. Zero configuration.
  - *Event-based* (optional): the router subscribes to vLLM KV-cache events for an exact view, useful when cache churn is high.
- **Baselines built in:** `round-robin` and `least-loaded`, so you can measure the benefit on your own traffic.
- **Replay tool:** run recorded traces through any policy offline, with no GPUs, and compare cache-hit rate and load skew.
- **Prometheus metrics:** per-worker hit estimates, routing decisions, spill rate, queue depth, and latency.

## Use cases

Muninn helps most when requests share long prefixes:

| Workload | Why it benefits |
|---|---|
| Shared system prompts | Every request begins with the same instructions, so they should land on a warm worker. |
| Multi-turn chat | Each turn resends the full history; only the newest message is new. |
| Agent and tool-calling loops | Tool descriptions and prior steps are resent on every iteration. |
| RAG with a shared context block | Many questions over the same document or knowledge chunk. |
| Few-shot or templated prompts | A long fixed template with a short variable tail. |
| Batch jobs over one instruction | Large offline runs that reuse one prompt scaffold. |

It will not help much when prompts are almost all unique, or when you only run a single instance.

## Where it fits

Muninn is for teams running roughly 2 to 16 vLLM instances on plain VMs, bare metal or Docker Compose, who want prefix-aware routing without adopting a platform.

If you already run a large Kubernetes-based serving stack, the existing projects below are likely a better fit. This table reflects public documentation as of December 2026; check each project for current details.

| Project | Notes |
|---|---|
| SGLang router | Standalone Rust router with a cache-aware policy, designed around SGLang workers. |
| NVIDIA Dynamo KV router | Event-driven radix-tree indexer; KV mode relies on dynamic discovery (etcd). |
| llm-d | Kubernetes-native endpoint picker on the Gateway API Inference Extension. |
| AMD Infera | Engine-agnostic kv-aware routing; its documented setup uses etcd. |
| vLLM Production Stack | Python router in a Helm-based reference stack. |

Muninn's niche is deployment simplicity plus an honest, reproducible way to compare routing policies on your own traces.

## How it works

```
            clients (OpenAI API)
                    |
              +-----v------+
              | Muninn|
              |  - parse   |  1. fingerprint the prompt prefix
              |  - score   |  2. score each worker: overlap vs load
              |  - route   |  3. forward, stream tokens back
              |  - learn   |  4. update the per-worker prefix index
              +--+---+---+-+
                 |   |   |
             vLLM A  B   C       (unmodified)
```

**Scoring.** For each healthy worker:

```
score = overlap_weight * estimated_cached_prefix_fraction
        - load_weight   * normalized_queue_depth
```

The highest score wins. If the warm worker's load penalty outweighs its overlap, the request goes elsewhere (affinity breaking). A small fraction of requests can be steered to a cold worker on purpose to seed additional caches.

**Prefix index.** A radix tree over prompt chunks, per worker, with LRU-style expiry sized to the worker's cache capacity. In approximate mode, chunks come from the rendered prompt; an exact tokenizer-aware mode is planned.

**Load signal.** Local in-flight request counts, optionally refined by each worker's own Prometheus metrics (running and waiting requests).

## Quick start (planned CLI)

```bash
# 1. start your vLLM workers as usual
vllm serve Qwen/Qwen3-8B --port 8000   # on each machine

# 2. run the router
muninn \
  --worker http://gpu1:8000 \
  --worker http://gpu2:8000 \
  --policy prefix-aware \
  --listen 0.0.0.0:9000

# 3. use it like any OpenAI-compatible endpoint
curl http://localhost:9000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-8B", "messages": [{"role": "user", "content": "Hello"}]}'
```

Or with a config file (`configs/muninn.toml`):

```toml
listen = "0.0.0.0:9000"
policy = "prefix-aware"        # prefix-aware | least-loaded | round-robin

[[workers]]
url = "http://gpu1:8000"
capacity = 8

[[workers]]
url = "http://gpu2:8000"
capacity = 8

[scoring]
overlap_weight = 1.0
load_weight = 0.5
seed_fraction = 0.0            # share of requests steered to colder workers

[prefix]
chunk_bytes = 128
index_capacity = 8192

[monitor]
interval_ms = 1000
timeout_ms = 800
```

CLI flags (`--worker`, `--policy`, `--listen`) override file values; `--worker` replaces the file's worker list.

> **Known limitation (approximate mode):** if a worker restarts with an empty KV cache, the router still believes its old prefixes until they age out. A `forget_worker(id)` hook on healthy → unhealthy → healthy transitions is planned.

### Event-based cache view (optional, planned)

For an exact view, workers publish KV-cache events and the router subscribes to them. Depending on your vLLM version, you may need stable block hashes across restarts (for example by setting `PYTHONHASHSEED=0` on workers); check the vLLM documentation for your version.

## Replay and benchmarking

The `huginn` tool generates synthetic workloads and replays traces through the exact same `muninn-core` policies offline, with no GPUs:

```bash
# Generate a synthetic trace with Poisson arrivals
huginn gen --kind shared-system --requests 500 --rate 10 --seed 42 --out trace.jsonl

# Compare all three policies on the same trace
huginn run --trace trace.jsonl --workers 4 \
  --policy round-robin --policy least-loaded --policy prefix-aware
```

It models **routing decisions and queueing dynamics**, not real GPU latency: **latency numbers (`TTFT p50/p95/p99`, `Makespan`) are relative model units, not predicted real-GPU latencies.** Use it to rank policies, then confirm on real workers.

### Metric definitions

- **Chunk hit rate (`Hit%`):** `sum(matched_chunks) / sum(total_chunks)` measured against the simulated workers' **true** prefix caches at request start time (chunk-weighted so longer prompts count more).
- **Spill rate (`Spill%`):** among requests where at least one worker was warm (`best_overlap > 0`), the fraction routed to a worker with strictly less overlap than the warmest worker (excluding deliberate seeding).
- **Seed rate (`Seed%`):** fraction of requests deliberately steered to a colder worker when `seed_fraction > 0`.
- **Load skew (`Skew`):** `max_requests_per_worker / mean_requests_per_worker` (`1.00x` is perfectly balanced).
- **Relative TTFT p50 / p95 / p99:** nearest-rank percentiles of `queue_wait_us + prefill_us` in relative model units.
- **Makespan:** completion time of the last request in relative model units.

Trace formats: native JSONL (`t_ms`, `model`, `messages`, `output_tokens`), plus optional Mooncake-style `hash_ids` traces (`--format mooncake`). Note that Mooncake mapping is an approximation: router chunks are not identical to vLLM/Mooncake token blocks.

### Local demo without GPUs

```bash
bash scripts/demo.sh
```

See [docs/benchmarking.md](docs/benchmarking.md) for the real-worker benchmarking suite in `bench/`.

## Non-goals

- Modifying vLLM, the model, or CUDA kernels.
- Replacing Kubernetes-scale platforms.
- Predicting GPU latency in the replay tool.

## Contributing

Issues, traces from real workloads (anonymized), and benchmark reproductions are especially welcome.

## License

Apache-2.0