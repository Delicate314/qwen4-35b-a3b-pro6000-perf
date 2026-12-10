#!/usr/bin/env python3
"""Apples-to-apples Speed + Quality A/B benchmark for Qwen4-35B-A3B FP8 vs NVFP4."""
import json
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8000"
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

TESTS = [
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
        "expect": "41404.04",  # (47*14 + 63*19 + 29*31)=658+1197+899=2754; *18=49572; *0.88=43623.36; -1250=42373.36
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
        "desc": "Long-context ~10K needle (Cold, T=0)",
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
        "desc": "Long-context ~10K follow-up (Warm Cache, T=0)",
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


def run_one(t):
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
        f"{BASE}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    usage = None
    reasoning_parts = []
    content_parts = []
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: ") or line[6:] == "[DONE]":
                continue
            obj = json.loads(line[6:])
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                c = delta.get("content") or ""
                if r:
                    reasoning_parts.append(r)
                if c:
                    content_parts.append(c)
                if ttft is None and (r or c):
                    ttft = time.perf_counter() - t0
            if obj.get("usage"):
                usage = obj["usage"]
    total = time.perf_counter() - t0
    comp = (usage or {}).get("completion_tokens", 0)
    pt = (usage or {}).get("prompt_tokens", 0)
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    dec_s = max(total - (ttft or 0), 1e-6)
    res = {
        "id": t["id"],
        "desc": t["desc"],
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": comp,
        "ttft_ms": round((ttft or 0) * 1000, 1),
        "total_ms": round(total * 1000, 1),
        "decode_tps": round(comp / dec_s, 1),
        "e2e_tps": round(comp / total, 1),
        "reasoning": "".join(reasoning_parts),
        "content": "".join(content_parts),
    }
    print(
        f"[{res['id']:14s}] pt={pt:5d} cached={cached:5d} comp={comp:4d} "
        f"ttft={res['ttft_ms']:6.1f}ms decode={res['decode_tps']:6.1f} tok/s e2e={res['e2e_tps']:6.1f} tok/s",
        flush=True,
    )
    return res


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "run"
    out_path = sys.argv[2] if len(sys.argv) > 2 else f"/tmp/ab_{tag}.json"
    # Warmup 1 short call
    run_one({"id": "warmup", "desc": "warmup", "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 16, "temperature": 0.0})
    results = [run_one(t) for t in TESTS]
    # Note expected math exact: 47*14+63*19+29*31 = 2754; *18 = 49572; *0.88 = 43623.36; -1250 = 42373.36
    # Needle exact: node_0314 temp_c=40+(314%25)=54, bw_gbs=1500+(314*13%280)=1662, 948271 + 54*1662 = 1038019
    summary = {
        "tag": tag,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "avg_decode_tps": round(sum(r["decode_tps"] for r in results) / len(results), 1),
        "results": results,
    }
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"SAVED {out_path} | avg_decode_tps={summary['avg_decode_tps']}")


if __name__ == "__main__":
    main()
