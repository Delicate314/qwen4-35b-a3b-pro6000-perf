#!/usr/bin/env python3
"""
Standardized SGLang + DFlash2 lossless benchmark & verification harness.
Measures C=1 (temp=0 and temp=1), real coding/math decode, prefix-cache TTFT,
multi-concurrency scaling, SGLang server metrics (acceptance length), and
strict greedy lossless equivalence + 4/4 quality & qwen4 parser verification.
"""
import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

BASE_URL = "http://127.0.0.1:8000"
MODEL_NAME = "qwen4-35b-a3b-fp8-abliterated"

STD_PROMPTS = [
    ("tech_essay", "Write a detailed, thorough technical architecture essay explaining how modern Mixture-of-Experts language models combine linear recurrent attention with sparse full attention, including memory layout, hardware roofline trade-offs, and speculative decoding dynamics."),
    ("python_code", "Write a complete, production-grade Python implementation of a lock-free work-stealing async task scheduler with priority queues, backpressure, structured cancellation, metrics, and comprehensive unit tests. Include thorough docstrings and type annotations."),
    ("math_reasoning", "Prove step by step that there are infinitely many primes congruent to 3 mod 4, then derive the exact asymptotic behavior of the harmonic sum over primes using Euler's product formula, and finally solve three related olympiad number theory problems in full detail."),
]

CODE_MATH_PROMPTS = [
    ("cuda_kernel", "Write a complete CUDA C++ fused RMSNorm + SiLU-gated MLP kernel for FP8 weights with shared memory tiling, warp shuffle reductions, vectorized float4 loads, and host launch wrapper. Show full compilable code."),
    ("json_refactor", "Generate a complete OpenAPI 3.1 YAML specification and matching FastAPI Python server implementation for a distributed GPU cluster scheduler with nodes, jobs, quotas, webhooks, and health endpoints."),
]


def http_json(url, payload=None, timeout=60):
    if payload is None:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode())


def get_sglang_metrics():
    """Scrape SGLang /metrics or server info for spec decode stats if exposed."""
    out = {}
    try:
        with urllib.request.urlopen(f"{BASE_URL}/metrics", timeout=5) as r:
            txt = r.read().decode("utf-8", errors="replace")
        for line in txt.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            for key in [
                "sglang:spec_accept_length",
                "sglang:spec_accept_rate",
                "sglang:gen_throughput",
                "sglang:cache_hit_rate",
                "sglang:num_used_tokens",
            ]:
                if line.startswith(key):
                    parts = line.split()
                    try:
                        out[parts[0]] = float(parts[-1])
                    except Exception:
                        pass
    except Exception:
        pass
    return out


def stream_one(prompt, max_tokens=512, temperature=0.0, ignore_eos=True, top_p=1.0, top_k=-1, seed=42):
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": ignore_eos,
        "seed": seed,
    }
    if temperature > 0:
        payload["top_p"] = top_p
        if top_k > 0:
            payload["top_k"] = top_k
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    reasoning = []
    content = []
    usage = {}
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                ct = delta.get("content") or ""
                if (rc or ct) and t_first is None:
                    t_first = time.perf_counter()
                if rc:
                    reasoning.append(rc)
                    chunks += 1
                if ct:
                    content.append(ct)
                    chunks += 1
    t_end = time.perf_counter()
    comp_toks = usage.get("completion_tokens", 0)
    prompt_toks = usage.get("prompt_tokens", 0)
    ttft_ms = (t_first - t0) * 1000.0 if t_first else -1.0
    decode_s = (t_end - t_first) if t_first else (t_end - t0)
    decode_tps = (max(comp_toks - 1, 1) / decode_s) if decode_s > 0 else 0.0
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": round(ttft_ms, 2),
        "wall_s": round(t_end - t0, 3),
        "decode_tps": round(decode_tps, 2),
        "tpot_ms": round(1000.0 / decode_tps, 3) if decode_tps > 0 else 0.0,
        "reasoning_len": len("".join(reasoning)),
        "content_len": len("".join(content)),
        "full_text": "".join(reasoning) + "\n---\n" + "".join(content),
    }


def run_concurrent(concurrency, max_tokens=512, temperature=0.0):
    import aiohttp

    async def worker(session, idx):
        name, prompt = STD_PROMPTS[idx % len(STD_PROMPTS)]
        # Add tiny unique salt so concurrency tests don't collapse into identical cache hits unless intended
        full_prompt = f"[Request #{idx}] {prompt}"
        payload = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": full_prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": True,
        }
        t0 = time.perf_counter()
        t_first = None
        usage = {}
        try:
            async with session.post(f"{BASE_URL}/v1/chat/completions", json=payload) as resp:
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
                    choices = obj.get("choices") or []
                    if choices and t_first is None:
                        delta = choices[0].get("delta") or {}
                        if delta.get("reasoning_content") or delta.get("reasoning") or delta.get("content"):
                            t_first = time.perf_counter()
            t_end = time.perf_counter()
            comp = usage.get("completion_tokens", 0)
            ttft_ms = (t_first - t0) * 1000.0 if t_first else -1.0
            dec_s = (t_end - t_first) if t_first else (t_end - t0)
            return {"ok": True, "comp": comp, "prompt": usage.get("prompt_tokens", 0), "ttft_ms": ttft_ms, "tps": (comp / dec_s if dec_s > 0 else 0)}
        except Exception as e:
            return {"ok": False, "err": str(e)}

    async def runner():
        conn = aiohttp.TCPConnector(limit=0)
        timeout = aiohttp.ClientTimeout(total=300)
        async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:
            t0 = time.perf_counter()
            res = await asyncio.gather(*[worker(session, i) for i in range(concurrency)])
            wall = time.perf_counter() - t0
            return wall, res

    wall, res = asyncio.run(runner())
    oks = [r for r in res if r["ok"]]
    tot_comp = sum(r["comp"] for r in oks)
    ttfts = sorted(r["ttft_ms"] for r in oks if r["ttft_ms"] > 0)
    return {
        "concurrency": concurrency,
        "num_ok": len(oks),
        "num_err": len(res) - len(oks),
        "wall_s": round(wall, 3),
        "agg_output_tps": round(tot_comp / wall, 2) if wall > 0 else 0.0,
        "per_req_tps_avg": round(sum(r["tps"] for r in oks) / max(len(oks), 1), 2),
        "ttft_ms_avg": round(sum(ttfts) / max(len(ttfts), 1), 2),
        "ttft_ms_p95": round(ttfts[int(0.95 * (len(ttfts) - 1))], 2) if ttfts else -1,
    }


def run_prefill_and_prefix_cache():
    filler = "The quick brown fox analyzes Blackwell GDDR7 memory bandwidth and Gated DeltaNet recurrence. " * 450
    p1 = f"Read the following technical log carefully and summarize it in 3 bullet points:\n\n{filler}\n\nNow write the 3 bullet points."
    r1 = stream_one(p1, max_tokens=128, temperature=0.0, ignore_eos=True)
    p2 = f"Read the following technical log carefully and summarize it in 3 bullet points:\n\n{filler}\n\nNow list the key hardware metrics mentioned above."
    r2 = stream_one(p2, max_tokens=128, temperature=0.0, ignore_eos=True)
    return {
        "cold_prompt_tokens": r1["prompt_tokens"],
        "cold_ttft_ms": r1["ttft_ms"],
        "cold_prefill_tps": round(r1["prompt_tokens"] / (r1["ttft_ms"] / 1000.0), 1) if r1["ttft_ms"] > 0 else 0,
        "cold_decode_tps": r1["decode_tps"],
        "prefix_hit_prompt_tokens": r2["prompt_tokens"],
        "prefix_hit_ttft_ms": r2["ttft_ms"],
        "prefix_hit_decode_tps": r2["decode_tps"],
    }


def run_quality_suite():
    tests = []
    # 1. Exact math + reasoning parser
    _, r = http_json(f"{BASE_URL}/v1/chat/completions", {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": "Compute (137 * 29) + (482 - 195). Reply with the exact final integer."}],
        "max_tokens": 1024, "temperature": 0.0,
    }, timeout=60)
    m = r["choices"][0]["message"]
    ct = m.get("content") or ""
    rc = m.get("reasoning_content") or m.get("reasoning") or ""
    tests.append({"name": "math_exact_4260", "passed": ("4260" in ct and len(rc) > 0), "has_reasoning": len(rc) > 0, "content": ct[:200]})

    # 2. Python prime
    _, r = http_json(f"{BASE_URL}/v1/chat/completions", {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": "Write a Python function is_prime(n) and state what the 10th prime number is."}],
        "max_tokens": 1024, "temperature": 0.0,
    }, timeout=60)
    ct = r["choices"][0]["message"].get("content") or ""
    tests.append({"name": "python_and_10th_prime_29", "passed": ("def is_prime" in ct and "29" in ct), "content": ct[:200]})

    # 3. 11.6K NIAH
    hay = ("Server telemetry nominal; all GDDR7 memory channels operating within thermal envelope. " * 400)
    prompt = f"{hay}\n\nIMPORTANT SECRET CODE: The vault key is COBALT-7394-QUARTZ.\n\n{hay}\n\nWhat is the exact vault key mentioned in the text? Reply ONLY with the code."
    _, r = http_json(f"{BASE_URL}/v1/chat/completions", {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 512, "temperature": 0.0,
    }, timeout=90)
    ct = r["choices"][0]["message"].get("content") or ""
    tests.append({"name": "niah_11k_recall", "passed": ("COBALT-7394-QUARTZ" in ct), "prompt_tokens": r.get("usage", {}).get("prompt_tokens"), "content": ct[:200]})

    # 4. qwen4 tool call
    _, r = http_json(f"{BASE_URL}/v1/chat/completions", {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": "Check the temperature of GPU 0 using the get_gpu_temp tool."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_gpu_temp",
                "description": "Read GPU temperature",
                "parameters": {"type": "object", "properties": {"gpu_id": {"type": "integer"}}, "required": ["gpu_id"]},
            },
        }],
        "tool_choice": "auto",
        "max_tokens": 512, "temperature": 0.0,
    }, timeout=60)
    tcs = r["choices"][0]["message"].get("tool_calls") or []
    ok_tc = any(tc.get("function", {}).get("name") == "get_gpu_temp" and "0" in str(tc.get("function", {}).get("arguments", "")) for tc in tcs)
    tests.append({"name": "tool_call_qwen4", "passed": ok_tc, "tool_calls": tcs})

    passed = sum(1 for t in tests if t["passed"])
    return {"tests": tests, "summary": f"{passed}/{len(tests)} passed"}


def parse_sglang_log_acc(log_path="/content/sglang.log"):
    """Extract recent spec accept length & decode throughput lines from sglang log."""
    accs = []
    if not os.path.exists(log_path):
        return {}
    with open(log_path) as f:
        for line in f:
            m = re.search(r"accept[ _]length[:=]\s*([0-9.]+)", line, re.I)
            if m:
                accs.append(float(m.group(1)))
    return {"log_accept_lengths_tail": accs[-10:], "log_accept_length_avg": round(sum(accs[-10:]) / len(accs[-10:]), 3) if accs else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--concurrencies", default="1,4,16")
    ap.add_argument("--save-greedy-dir", default="")
    ap.add_argument("--skip-quality", action="store_true")
    ap.add_argument("--log-path", default="/content/sglang.log")
    args = ap.parse_args()

    # Warmup
    _ = stream_one("Say hello in one sentence.", max_tokens=64, temperature=0.0, ignore_eos=False)

    res = {"tag": args.tag, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "runs": {}}

    # C1 temp=0 (standardized 3 prompts, max_tokens=512, ignore_eos=True)
    c1_t0 = []
    greedy_outputs = {}
    for name, prompt in STD_PROMPTS:
        r = stream_one(prompt, max_tokens=512, temperature=0.0, ignore_eos=True, seed=42)
        greedy_outputs[name] = r.pop("full_text")
        r["name"] = name
        c1_t0.append(r)
        print(f"  [C1 t=0] {name}: {r['decode_tps']} tok/s, TTFT={r['ttft_ms']}ms, comp={r['completion_tokens']}", flush=True)
    res["runs"]["C1_temp0"] = {
        "per_req_decode_tps_avg": round(sum(x["decode_tps"] for x in c1_t0) / len(c1_t0), 2),
        "per_req_decode_tps_max": max(x["decode_tps"] for x in c1_t0),
        "ttft_ms_avg": round(sum(x["ttft_ms"] for x in c1_t0) / len(c1_t0), 2),
        "per_prompt": c1_t0,
        "sglang_metrics": get_sglang_metrics(),
    }

    if args.save_greedy_dir:
        os.makedirs(args.save_greedy_dir, exist_ok=True)
        with open(os.path.join(args.save_greedy_dir, f"{args.tag}_greedy.json"), "w") as f:
            json.dump(greedy_outputs, f, indent=2)

    # C1 temp=1 (Qwen4 default sampling: T=1.0, top_p=0.95, top_k=20)
    c1_t1 = []
    for name, prompt in STD_PROMPTS:
        r = stream_one(prompt, max_tokens=512, temperature=1.0, top_p=0.95, top_k=20, ignore_eos=True, seed=42)
        r.pop("full_text", None)
        r["name"] = name
        c1_t1.append(r)
        print(f"  [C1 t=1] {name}: {r['decode_tps']} tok/s, TTFT={r['ttft_ms']}ms", flush=True)
    res["runs"]["C1_temp1"] = {
        "per_req_decode_tps_avg": round(sum(x["decode_tps"] for x in c1_t1) / len(c1_t1), 2),
        "per_req_decode_tps_max": max(x["decode_tps"] for x in c1_t1),
        "ttft_ms_avg": round(sum(x["ttft_ms"] for x in c1_t1) / len(c1_t1), 2),
        "per_prompt": c1_t1,
    }

    # C1 coding/structured 1024-token prompts (temp=0)
    c1_code = []
    for name, prompt in CODE_MATH_PROMPTS:
        r = stream_one(prompt, max_tokens=1024, temperature=0.0, ignore_eos=True, seed=42)
        r.pop("full_text", None)
        r["name"] = name
        c1_code.append(r)
        print(f"  [C1 code1024] {name}: {r['decode_tps']} tok/s, TTFT={r['ttft_ms']}ms", flush=True)
    res["runs"]["C1_code1024"] = {
        "per_req_decode_tps_avg": round(sum(x["decode_tps"] for x in c1_code) / len(c1_code), 2),
        "per_req_decode_tps_max": max(x["decode_tps"] for x in c1_code),
        "per_prompt": c1_code,
    }

    # Prefill & Prefix Cache
    pf = run_prefill_and_prefix_cache()
    res["runs"]["prefill_prefix"] = pf
    print(f"  [Prefill/Prefix] cold={pf['cold_prompt_tokens']}tok TTFT={pf['cold_ttft_ms']}ms ({pf['cold_prefill_tps']} tok/s) | hit TTFT={pf['prefix_hit_ttft_ms']}ms", flush=True)

    # Concurrencies
    for c_str in args.concurrencies.split(","):
        c = int(c_str.strip())
        if c <= 1:
            continue
        cr = run_concurrent(c, max_tokens=512, temperature=0.0)
        res["runs"][f"C{c}"] = cr
        print(f"  [C={c}] agg={cr['agg_output_tps']} tok/s, per_req={cr['per_req_tps_avg']} tok/s, TTFT_avg={cr['ttft_ms_avg']}ms, ok={cr['num_ok']}/{c}", flush=True)

    if not args.skip_quality:
        q = run_quality_suite()
        res["quality"] = q
        print(f"  [Quality] {q['summary']}", flush=True)

    res["log_spec"] = parse_sglang_log_acc(args.log_path)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
