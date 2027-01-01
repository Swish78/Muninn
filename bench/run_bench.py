#!/usr/bin/env python3
"""Replay a JSONL trace against a running Muninn endpoint and record TTFT & E2E latencies."""

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx


async def send_one(
    client: httpx.AsyncClient,
    url: str,
    record: dict,
    model_override: str | None,
    start_wall: float,
) -> dict:
    delay_s = record.get("t_ms", 0) / 1000.0
    wait_s = (start_wall + delay_s) - time.monotonic()
    if wait_s > 0:
        await asyncio.sleep(wait_s)

    payload = {
        "model": model_override or record.get("model", ""),
        "messages": record["messages"],
        "max_tokens": record.get("output_tokens", 64),
        "stream": True,
    }
    t0 = time.monotonic()
    ttft_ms = None
    worker = None
    status = 0

    async with client.stream("POST", f"{url}/v1/chat/completions", json=payload) as resp:
        status = resp.status_code
        worker = resp.headers.get("x-muninn-worker")
        async for chunk in resp.aiter_bytes():
            if ttft_ms is None and chunk:
                ttft_ms = (time.monotonic() - t0) * 1000.0

    e2e_ms = (time.monotonic() - t0) * 1000.0
    return {
        "t_ms": record.get("t_ms", 0),
        "status": status,
        "worker": worker,
        "ttft_ms": ttft_ms,
        "e2e_ms": e2e_ms,
    }


async def run_trace(args: argparse.Namespace) -> None:
    records = [
        json.loads(line)
        for line in args.trace.read_text().splitlines()
        if line.strip()
    ]
    limits = httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency)
    async with httpx.AsyncClient(timeout=None, limits=limits) as client:
        start_wall = time.monotonic()
        tasks = [
            send_one(client, args.url.rstrip("/"), rec, args.model, start_wall)
            for rec in records
        ]
        results = await asyncio.gather(*tasks)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r) for r in results) + "\n")
    ok = sum(1 for r in results if r["status"] == 200)
    print(f"Completed {ok}/{len(results)} requests -> {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a trace against Muninn")
    parser.add_argument("--url", default="http://127.0.0.1:9000")
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--concurrency", type=int, default=64)
    args = parser.parse_args()
    asyncio.run(run_trace(args))


if __name__ == "__main__":
    main()
