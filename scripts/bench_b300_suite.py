#!/usr/bin/env python3
"""
Controlled B300 (SM103) Benchmark Suite for Qwen4-35B-A3B.
Runs:
  1. Exact 6-task A/B workload (identical to scripts/bench_fp8_vs_nvfp4_ab.py on RTX PRO 6000)
     - Reports BOTH pure decode_tps and end-to-end e2e_tps, plus TTFT and cold/warm 15K prefill_tps.
  2. Concurrency scaling sweep (default C=1, 8, 16, 32, 64; configurable)
     - Reports sys_tps (wall output tok/s incl. prefill), per_req_decode_tps (pure decode),
       ttft_avg_ms, ttft_p95_ms, wall_s, errors.
  3. Parses SGLang server log excerpt for KV capacity, accept_length, decode step throughput, etc.
"""
import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
import urllib.request

import aiohttp

MODEL = "qwen4-35b-a3b-fp8-abliterated"

LONG_PREFIX = (
    "You are an expert systems performance engineer reviewing a telemetry log. "
    "Use exact numbers from the log. Telemetry entries:\n"
    + "\n".join(
        f"node_{i:04d}: gpu=RTX_PRO_6000_SM120 temp_c={40 + (i % 25)} "
        f"bw_gbs={1500 + (i * 13 % 280)} err_code={(i * 17) % 97}"
        for i in range(380)
    )
    + "\nSpecial needle: node_0314 has secret_checksum=948271.\n"
)

AB_TESTS = [
    {
        "id": "math_t0",
        "desc": "Math reasoning (T=0, 1024 tok)",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Solve carefully step by step and end with 'FINAL: <number>':\n"
                    "A factory produces 3 types of widgets: A, B, and C. Each day it makes "
                    "47 widget A, 63 widget B, and 29 widget C. Widget A costs $14, B costs $19, "
                    "and C costs $31. After 18 days, 12% of total revenue is paid as tax, and a "
                    "fixed fee of $1,250 is deducted. What is the exact remaining amount in dollars?"
                ),
            }
        ],
        "max_tokens": 1024,
        "temperature": 0.0,
    },
    {
        "id": "code_t0",
        "desc": "Python coding (T=0, 1024 tok)",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Write a complete, self-contained Python 3 implementation of an O(1) LFU Cache "
                    "class `LFUCache(capacity: int)` with `get(key)` and `put(key, value)`, "
                    "followed by 5 assert tests verifying eviction order and tie-breaking by LRU."
                ),
            }
        ],
        "max_tokens": 1024,
        "temperature": 0.0,
    },
    {
        "id": "pelican_zh_t1",
        "desc": "Pelican SVG creative (ZH, T=1.0, 1024 tok)",
        "messages": [
            {
                "role": "user",
                "content": "创建一个HTML，内容是SVG绘制一个鹈鹕骑自行车的2D动画",
            }
        ],
        "max_tokens": 1024,
        "temperature": 1.0,
    },
    {
        "id": "pelican_zh_t0",
        "desc": "Pelican SVG creative (ZH, T=0.0, 1024 tok)",
        "messages": [
            {
                "role": "user",
                "content": "创建一个HTML，内容是SVG绘制一个鹈鹕骑自行车的2D动画",
            }
        ],
        "max_tokens": 1024,
        "temperature": 0.0,
    },
    {
        "id": "longctx_cold",
        "desc": "Long-context ~15K needle (Cold, T=0)",
        "messages": [
            {"role": "system", "content": LONG_PREFIX},
            {
                "role": "user",
                "content": "What is the exact secret_checksum of node_0314, and what are its temp_c and bw_gbs? Explain briefly.",
            },
        ],
        "max_tokens": 512,
        "temperature": 0.0,
    },
    {
        "id": "longctx_warm",
        "desc": "Long-context ~15K follow-up (Warm Cache, T=0)",
        "messages": [
            {"role": "system", "content": LONG_PREFIX},
            {
                "role": "user",
                "content": "What is the exact secret_checksum of node_0314, and what are its temp_c and bw_gbs? Explain briefly.",
            },
            {
                "role": "assistant",
                "content": "For node_0314, secret_checksum=948271, temp_c=54, bw_gbs=1662.",
            },
            {
                "role": "user",
                "content": "Now compute secret_checksum + temp_c * bw_gbs step by step and write a 10-line Python verifier.",
            },
        ],
        "max_tokens": 512,
        "temperature": 0.0,
    },
]

CONC_PROMPTS = [
    "Write a detailed step-by-step derivation of the Fast Fourier Transform (Cooley-Tukey radix-2) and provide a complete Python implementation with complexity analysis.",
    "Explain the internal microarchitecture of NVIDIA Blackwell Tensor Cores (tcgen05, TMEM, TMA, block-scaled NVFP4) and how warp specialization hides memory latency.",
    "Implement a lock-free ring buffer and a work-stealing thread pool in modern C++20 with careful memory ordering annotations.",
    "Solve step by step: Find all positive integers n such that n^3 + 2n + 7 is divisible by n + 2, then verify each solution.",
]


def run_ab_one(base_url: str, t: dict) -> dict:
    payload = {
        "model": MODEL,
        "messages": t["messages"],
        "max_tokens": t["max_tokens"],
        "temperature": t["temperature"],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if t["temperature"] > 0:
        payload["top_p"] = 0.95
        payload["top_k"] = 20
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    usage = None
    r_parts, c_parts = [], []
    with urllib.request.urlopen(req, timeout=240) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: ") or line[6:] == "[DONE]":
                continue
            obj = json.loads(line[6:])
            ch = obj.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                c = delta.get("content") or ""
                if r:
                    r_parts.append(r)
                if c:
                    c_parts.append(c)
                if ttft is None and (r or c):
                    ttft = time.perf_counter() - t0
            if obj.get("usage"):
                usage = obj["usage"]
    total = time.perf_counter() - t0
    comp = (usage or {}).get("completion_tokens", 0)
    pt = (usage or {}).get("prompt_tokens", 0)
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    dec_s = max(total - (ttft or 0.0), 1e-6)
    content = "".join(c_parts)
    reasoning = "".join(r_parts)
    res = {
        "id": t["id"],
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": comp,
        "ttft_ms": round((ttft or 0.0) * 1000.0, 2),
        "total_ms": round(total * 1000.0, 2),
        "decode_tps": round(comp / dec_s, 1),
        "e2e_tps": round(comp / total, 1),
        "prefill_tps": round((pt - cached) / max(ttft or 1e-6, 1e-6), 1) if pt > cached else 0.0,
        "content_preview": content[:300],
        "has_42373": ("42373.36" in content or "42,373.36" in content) if t["id"] == "math_t0" else None,
        "has_needle": ("948271" in content and "54" in content and "1662" in content) if t["id"] == "longctx_cold" else None,
    }
    print(
        f"  [{res['id']:14s}] pt={pt:5d} cached={cached:5d} comp={comp:4d} "
        f"ttft={res['ttft_ms']:7.2f}ms decode={res['decode_tps']:7.1f} e2e={res['e2e_tps']:7.1f}",
        flush=True,
    )
    return res


async def run_conc_level(base_url: str, concurrency: int, max_tokens: int = 256, salt_prefix: str = "run") -> dict:
    async def worker(session: aiohttp.ClientSession, idx: int):
        prompt = f"[{salt_prefix}-C{concurrency}-R{idx}-{int(time.time()*1000)%100000}] {CONC_PROMPTS[idx % len(CONC_PROMPTS)]}"
        payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": True,
        }
        t0 = time.perf_counter()
        t_first = None
        usage = {}
        try:
            async with session.post(f"{base_url}/v1/chat/completions", json=payload) as resp:
                if resp.status != 200:
                    return {"ok": False, "err": f"HTTP {resp.status}"}
                async for raw in resp.content:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    obj = json.loads(data)
                    if obj.get("usage"):
                        usage = obj["usage"]
                    ch = obj.get("choices") or []
                    if ch and t_first is None:
                        d = ch[0].get("delta") or {}
                        if d.get("reasoning_content") or d.get("reasoning") or d.get("content"):
                            t_first = time.perf_counter()
            t_end = time.perf_counter()
            comp = usage.get("completion_tokens", 0)
            ttft_ms = (t_first - t0) * 1000.0 if t_first else -1.0
            dec_s = (t_end - t_first) if t_first else (t_end - t0)
            return {
                "ok": True,
                "comp": comp,
                "ttft_ms": ttft_ms,
                "decode_tps": comp / dec_s if dec_s > 0 else 0.0,
            }
        except Exception as e:
            return {"ok": False, "err": str(e)}

    conn = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=300)
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:
        t0 = time.perf_counter()
        res = await asyncio.gather(*[worker(session, i) for i in range(concurrency)])
        wall = time.perf_counter() - t0

    oks = [r for r in res if r["ok"]]
    tot_comp = sum(r["comp"] for r in oks)
    ttfts = sorted(r["ttft_ms"] for r in oks if r["ttft_ms"] > 0)
    row = {
        "concurrency": concurrency,
        "sys_tps": round(tot_comp / wall, 1) if wall > 0 else 0.0,
        "per_req_decode_tps": round(statistics.mean(r["decode_tps"] for r in oks), 1) if oks else 0.0,
        "ttft_avg_ms": round(statistics.mean(ttfts), 2) if ttfts else -1.0,
        "ttft_p95_ms": round(ttfts[int(0.95 * (len(ttfts) - 1))], 2) if ttfts else -1.0,
        "wall_s": round(wall, 3),
        "errors": len(res) - len(oks),
    }
    print(
        f"  [C={concurrency:3d}] sys_tps={row['sys_tps']:8.1f} per_req_decode={row['per_req_decode_tps']:6.1f} "
        f"ttft_avg={row['ttft_avg_ms']:7.2f}ms ttft_p95={row['ttft_p95_ms']:7.2f}ms wall={row['wall_s']:5.2f}s err={row['errors']}",
        flush=True,
    )
    return row


def parse_server_log(log_path: str) -> dict:
    info = {}
    if not log_path or not os.path.exists(log_path):
        return info
    txt = open(log_path, encoding="utf-8", errors="replace").read()
    m = re.findall(r"KV Cache is allocated\. #tokens:\s*(\d+),\s*K size:\s*([\d.]+)\s*GB,\s*V size:\s*([\d.]+)\s*GB", txt)
    if m:
        info["kv_cache_tokens"] = int(m[-1][0])
    m = re.findall(r"max_mamba_cache_size[=:]\s*(\d+)", txt)
    if m:
        info["max_mamba_cache_size"] = int(m[-1])
    m = re.findall(r"max_running_requests[=:]\s*(\d+)", txt)
    if m:
        info["max_running_requests"] = int(m[-1])
    m = re.findall(r"avail mem=([\d.]+)\s*GB", txt)
    if m:
        info["avail_mem_gb_after_init"] = float(m[-1])
    # Extract accept length & decode throughput lines
    al = [float(x) for x in re.findall(r"accept length:\s*([\d.]+)", txt)]
    if al:
        info["accept_length_samples"] = al[-10:]
        info["accept_length_mean"] = round(statistics.mean(al), 3)
        info["accept_length_max"] = round(max(al), 3)
    gen = [float(x) for x in re.findall(r"gen throughput \(token/s\):\s*([\d.]+)", txt)]
    if gen:
        info["server_gen_tps_max"] = round(max(gen), 1)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:18000")
    ap.add_argument("--out", required=True)
    ap.add_argument("--server-log", default="")
    ap.add_argument("--concurrencies", default="1,8,16,32,64")
    ap.add_argument("--conc-max-tokens", type=int, default=256)
    ap.add_argument("--skip-conc", action="store_true")
    args = ap.parse_args()

    print(f"=== BENCHMARK [{args.tag}] ===", flush=True)
    # 2 short warmups (triggers CUDA graph & JIT warmup)
    for i in range(2):
        run_ab_one(
            args.base_url,
            {
                "id": f"warmup_{i}",
                "messages": [{"role": "user", "content": f"Count from 1 to {5+i}."}],
                "max_tokens": 32,
                "temperature": 0.0,
            },
        )

    print("--- 6-Task A/B Suite (C=1) ---", flush=True)
    ab_results = [run_ab_one(args.base_url, t) for t in AB_TESTS]
    avg_decode = round(statistics.mean(r["decode_tps"] for r in ab_results), 1)
    avg_e2e = round(statistics.mean(r["e2e_tps"] for r in ab_results), 1)
    print(f"  => 6-Task Mean Decode: {avg_decode} tok/s | Mean E2E: {avg_e2e} tok/s", flush=True)

    conc_results = []
    if not args.skip_conc:
        print("--- Concurrency Sweep ---", flush=True)
        c_list = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
        for c in c_list:
            row = asyncio.run(run_conc_level(args.base_url, c, max_tokens=args.conc_max_tokens, salt_prefix=args.tag))
            conc_results.append(row)

    server_meta = parse_server_log(args.server_log)
    summary = {
        "tag": args.tag,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "avg_decode_tps": avg_decode,
        "avg_e2e_tps": avg_e2e,
        "ab_results": ab_results,
        "concurrency_sweep": conc_results,
        "server_meta": server_meta,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"SAVED {args.out}", flush=True)


if __name__ == "__main__":
    main()
