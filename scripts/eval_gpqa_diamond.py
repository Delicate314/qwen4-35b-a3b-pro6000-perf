#!/usr/bin/env python3
"""Full GPQA Diamond (198/198) evaluation harness for Qwen4-35B-A3B on SGLang."""
import argparse
import asyncio
import json
import re
import time
from typing import Any, Dict, List, Optional

import aiohttp
from datasets import load_dataset

BASE_URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL_NAME = "qwen4-35b-a3b-fp8-abliterated"


def extract_choice(text: str) -> Optional[str]:
    if not text:
        return None
    # 1. Check balanced \boxed{A..D}
    boxed = re.findall(r"\\boxed\{\s*(?:\\text\{)?\s*([A-D])\s*\}?\s*\}", text)
    if boxed:
        return boxed[-1].upper()
    # 2. Check "Answer: (A)" / "final answer is B" / "**C**"
    for pat in [
        r"(?:final\s+answer|correct\s+answer|answer)\s*(?:is|:)\s*\(?([A-D])\)?\b",
        r"\*\*([A-D])\*\*",
        r"(?:^|\n)\s*([A-D])\s*(?:\.|\)|$)",
    ]:
        m = re.findall(pat, text, flags=re.I)
        if m:
            return m[-1].upper()
    # 3. Last standalone A-D near the end
    tail = text[-120:]
    m = re.findall(r"\b([A-D])\b", tail)
    return m[-1].upper() if m else None


async def query_one(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    question: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> Dict[str, Any]:
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Answer the following multiple-choice question carefully. "
                    "End your response with the single capital letter of the correct choice "
                    "(A, B, C, or D) inside \\boxed{}, e.g. \\boxed{A}.\n\n"
                    + question
                ),
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    async with sem:
        t0 = time.perf_counter()
        ttft = None
        c_parts = []
        usage = {}
        finish_reason = None
        err = None
        try:
            async with session.post(BASE_URL, json=payload) as resp:
                if resp.status != 200:
                    err = f"HTTP {resp.status}: {(await resp.text())[:200]}"
                else:
                    async for raw in resp.content:
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data: "):
                            continue
                        body = line[6:]
                        if body == "[DONE]":
                            break
                        obj = json.loads(body)
                        ch = obj.get("choices") or []
                        if ch:
                            d = ch[0].get("delta") or {}
                            r = d.get("reasoning_content") or d.get("reasoning") or ""
                            c = d.get("content") or ""
                            if c:
                                c_parts.append(c)
                            if ttft is None and (r or c):
                                ttft = time.perf_counter() - t0
                            if ch[0].get("finish_reason"):
                                finish_reason = ch[0]["finish_reason"]
                        if obj.get("usage"):
                            usage = obj["usage"]
        except Exception as e:
            err = str(e)
        wall = time.perf_counter() - t0
        comp = usage.get("completion_tokens", 0)
        return {
            "content": "".join(c_parts),
            "completion_tokens": comp,
            "finish_reason": finish_reason,
            "ttft_ms": round((ttft or 0.0) * 1000.0, 1),
            "wall_s": round(wall, 3),
            "error": err,
        }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--out", default="/content/eval_gpqa_nvfp4.json")
    args = ap.parse_args()

    ds = load_dataset("fingertap/GPQA-Diamond", split="test")
    print(f"=== RUNNING GPQA-Diamond (n={len(ds)}, C={args.concurrency}, max_tokens={args.max_tokens}, T={args.temperature}) ===", flush=True)
    sem = asyncio.Semaphore(args.concurrency)
    timeout = aiohttp.ClientTimeout(total=1200)
    t0 = time.perf_counter()
    done = 0

    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def _wrap(i, row):
            nonlocal done
            res = await query_one(session, sem, row["question"], args.max_tokens, args.temperature, args.top_p, args.top_k)
            done += 1
            if done % 30 == 0 or done == len(ds):
                print(f"  [GPQA-Diamond] {done}/{len(ds)} done ({time.perf_counter()-t0:.1f}s)", flush=True)
            return i, row["answer"].strip().upper(), res

        out_list = await asyncio.gather(*[_wrap(i, row) for i, row in enumerate(ds)])

    wall = time.perf_counter() - t0
    out_list.sort(key=lambda x: x[0])

    passed = 0
    truncated = 0
    errors = 0
    tot_tok = 0
    records = []
    for i, gold, res in out_list:
        pred = extract_choice(res["content"])
        ok = (pred == gold)
        if ok:
            passed += 1
        if res["finish_reason"] == "length":
            truncated += 1
        if res["error"]:
            errors += 1
        tot_tok += res["completion_tokens"]
        records.append({
            "id": f"GPQA/{i}",
            "passed": ok,
            "pred": pred,
            "gold": gold,
            "completion_tokens": res["completion_tokens"],
            "finish_reason": res["finish_reason"],
            "ttft_ms": res["ttft_ms"],
            "error": res["error"],
            "content_tail": "" if ok else res["content"][-200:],
        })

    summary = {
        "benchmark": "GPQA-Diamond",
        "model": "RadixArk/Qwen4-35B-A3B-NVFP4 (Marlin W4A16 + GPU PLE + DFlash2)",
        "total": len(ds),
        "passed": passed,
        "pass_at_1_pct": round(passed * 100.0 / len(ds), 2),
        "official_chart_pct": 86.9,
        "truncated": truncated,
        "errors": errors,
        "wall_time_s": round(wall, 2),
        "total_completion_tokens": tot_tok,
        "agg_throughput_tps": round(tot_tok / max(wall, 1e-6), 1),
        "avg_output_tokens": round(tot_tok / len(ds), 1),
        "records": records,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(
        f">>> GPQA-Diamond RESULT: {passed}/{len(ds)} ({summary['pass_at_1_pct']:.2f}%) "
        f"[Official Qwen4-35B-A3B Chart: 86.9%] | trunc={truncated} err={errors} | "
        f"wall={wall:.1f}s | agg={summary['agg_throughput_tps']:.1f} tok/s | avg_tok={summary['avg_output_tokens']:.0f}",
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
