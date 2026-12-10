#!/usr/bin/env python3
"""
Local single-concurrency streaming speed check via localhost tunnel (http://127.0.0.1:8000).
Useful for cross-checking Agent Speed / dsh live tok/s against pure decode vs end-to-end tok/s.
"""
import argparse
import json
import time
import urllib.request

PROMPTS = [
    ("math_gsm8k", "A factory produces 180 widgets per hour for 6 hours a day, 5 days a week. After upgrading machines, hourly production increases by 25%, but 4% of widgets fail inspection. How many passing widgets are produced in 4 weeks? Show every step clearly.", 1024),
    ("python_code", "Implement in Python: (1) a lazy segment tree supporting range add and range sum, (2) an iterative quicksort with median-of-three pivot, and (3) comprehensive pytest unit tests.", 1536),
    ("chinese_code", "写一个完整的 Python 异步令牌桶限流器 AsyncTokenBucket，支持并发安全、突发容量、超时等待，并附上 pytest 异步测试用例和中文注释。", 1536),
]


def bench(base_url, model, name, prompt, max_tokens, temp):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temp > 0:
        payload["top_p"] = 0.95
        payload["top_k"] = 20
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0, t1, usage = time.perf_counter(), None, {}
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            s = raw.decode("utf-8", "replace").strip()
            if not s.startswith("data: ") or s == "data: [DONE]":
                continue
            obj = json.loads(s[6:])
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if ch and t1 is None:
                d = ch[0].get("delta") or {}
                if d.get("reasoning_content") or d.get("reasoning") or d.get("content"):
                    t1 = time.perf_counter()
    t2 = time.perf_counter()
    n = usage.get("completion_tokens", 0)
    ttft = (t1 - t0) * 1000.0 if t1 else -1.0
    dec_tps = (max(n - 1, 1) / (t2 - t1)) if t1 and t2 > t1 else 0.0
    wall_tps = n / (t2 - t0) if t2 > t0 else 0.0
    print(f"[{name:12s}] tokens={n:4d} | TTFT={ttft:6.1f}ms | pure_decode={dec_tps:6.1f} tok/s | end_to_end={wall_tps:6.1f} tok/s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen4-35b-a3b-fp8-abliterated")
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    with urllib.request.urlopen(f"{args.base_url}/health", timeout=10) as r:
        print(f"Health: {r.status} | endpoint={args.base_url} | temp={args.temperature}")
    for name, prompt, max_toks in PROMPTS:
        bench(args.base_url, args.model, name, prompt, max_toks, args.temperature)


if __name__ == "__main__":
    main()
