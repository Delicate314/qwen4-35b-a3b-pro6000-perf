#!/usr/bin/env python3
"""
Standardized vLLM performance benchmark harness for Qwen4-35B-A3B on RTX PRO 6000 Blackwell.
Measures:
  - Single-concurrency (C=1) streaming decode tok/s, TTFT, TPOT/ITL, step latency, MTP acceptance
  - Multi-concurrency (C=8, 32, 64, 96, 128, 256) aggregate throughput, per-req tok/s, TTFT p50/p95/avg
  - Prefill TTFT & throughput across prompt lengths (128, 2048, 8192 tokens)
  - GPU telemetry (power, SM/Mem clock, util) and vLLM /metrics spec-decode deltas.
"""
import argparse
import asyncio
import json
import os
import re
import statistics
import subprocess
import threading
import time
import urllib.request
from typing import Any

import aiohttp

BASE_URL = "http://127.0.0.1:8000"
MODEL_NAME = "qwen4-35b-a3b-fp8-abliterated"

# Diverse fixed prompts for C=1 reproducibility (no early EOS with ignore_eos=True)
C1_PROMPTS = [
    (
        "tech_essay",
        "Write a comprehensive, deeply technical architecture guide comparing NVIDIA Hopper (SM90) "
        "and Blackwell (SM100/SM120) GPU memory hierarchies, Tensor Core MMA instructions, warp "
        "specialization, TMA asynchronous copies, and FP8/NVFP4 block-scaled quantization for MoE LLM inference.",
    ),
    (
        "python_code",
        "Implement a complete, production-grade Python asyncio HTTP/2 reverse proxy with token-bucket "
        "rate limiting, circuit breaking, EWMA latency-based load balancing, Prometheus metrics export, "
        "and graceful shutdown. Include full type annotations and detailed docstrings.",
    ),
    (
        "math_reasoning",
        "Derive from first principles the Roofline performance model for a Mixture-of-Experts Transformer "
        "with Gated DeltaNet linear attention layers and sparse full-attention layers during batched "
        "autoregressive decoding with Multi-Token Prediction (MTP) speculative decoding.",
    ),
]

BASE_WORDS = (
    "quantum tensor matrix kernel latency throughput bandwidth cache memory schedule thread warp "
    "stream compute pipeline vector register instruction cycle clock frequency voltage thermal power "
    "network packet routing graph node edge vertex cluster shard replica consensus ledger protocol "
    "compiler optimizer fusion tiling layout stride alignment padding prefetch barrier atomic fence "
    "attention softmax rotary embedding projection expert router gating activation residual norm "
    "gradient hessian eigenvalue singular decomposition spectral fourier wavelet convolution filter "
    "database index btree transaction isolation snapshot recovery journal checkpoint compaction "
    "distributed partition consistent hashing bloom sketch hyperloglog trellis viterbi markov "
).split()


def make_unique_prompt(req_idx: int, approx_tokens: int = 128) -> str:
    """Create a unique prompt per request to prevent unintended prefix-cache sharing."""
    n = len(BASE_WORDS)
    words = [f"ReqID{req_idx:05d}"]
    # Deterministic per-request permutation
    step = (req_idx * 17 + 31) % n or 1
    pos = (req_idx * 53 + 7) % n
    # ~1.3 tokens per word on average
    num_words = max(20, int(approx_tokens / 1.25))
    for i in range(num_words):
        words.append(BASE_WORDS[(pos + i * step) % n])
    body = " ".join(words)
    return (
        f"Context block #{req_idx}: {body}\n\n"
        f"Task #{req_idx}: Summarize the technical themes above and write a detailed engineering analysis "
        f"covering performance bottlenecks, memory access patterns, and algorithmic tradeoffs."
    )


def scrape_metrics(base_url: str) -> dict[str, Any]:
    url = f"{base_url}/metrics"
    with urllib.request.urlopen(url, timeout=10) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    out: dict[str, Any] = {"per_pos_acc": {}, "per_pos_ver": {}}
    simple_keys = [
        "vllm:spec_decode_num_drafts_total",
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:spec_decode_num_verified_tokens_total",
        "vllm:generation_tokens_total",
        "vllm:prompt_tokens_total",
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_queries_total",
    ]
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        for k in simple_keys:
            if line.startswith(k + "{") or line.startswith(k + " "):
                val = float(line.rsplit(" ", 1)[-1])
                out[k] = val
        if line.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total{"):
            m = re.search(r'position="(\d+)"', line)
            if m:
                out["per_pos_acc"][int(m.group(1))] = float(line.rsplit(" ", 1)[-1])
        elif line.startswith("vllm:spec_decode_num_verified_tokens_per_pos_total{"):
            m = re.search(r'position="(\d+)"', line)
            if m:
                out["per_pos_ver"][int(m.group(1))] = float(line.rsplit(" ", 1)[-1])
    return out


def diff_metrics(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    drafts = after.get("vllm:spec_decode_num_drafts_total", 0) - before.get("vllm:spec_decode_num_drafts_total", 0)
    draft_toks = after.get("vllm:spec_decode_num_draft_tokens_total", 0) - before.get("vllm:spec_decode_num_draft_tokens_total", 0)
    acc_toks = after.get("vllm:spec_decode_num_accepted_tokens_total", 0) - before.get("vllm:spec_decode_num_accepted_tokens_total", 0)
    gen_toks = after.get("vllm:generation_tokens_total", 0) - before.get("vllm:generation_tokens_total", 0)
    prompt_toks = after.get("vllm:prompt_tokens_total", 0) - before.get("vllm:prompt_tokens_total", 0)
    per_pos = {}
    for pos, v_after in sorted(after.get("per_pos_acc", {}).items()):
        a_diff = v_after - before.get("per_pos_acc", {}).get(pos, 0)
        ver_diff = after.get("per_pos_ver", {}).get(pos, 0) - before.get("per_pos_ver", {}).get(pos, 0)
        per_pos[str(pos)] = round(a_diff / ver_diff, 4) if ver_diff > 0 else 0.0
    mean_acc_len = (1.0 + acc_toks / drafts) if drafts > 0 else 1.0
    return {
        "drafts": int(drafts),
        "draft_tokens": int(draft_toks),
        "accepted_tokens": int(acc_toks),
        "mean_acceptance_length": round(mean_acc_len, 4),
        "per_pos_acceptance_rate": per_pos,
        "server_gen_tokens": int(gen_toks),
        "server_prompt_tokens": int(prompt_toks),
    }


class GpuTelemetrySampler:
    def __init__(self, interval_s: float = 0.25):
        self.interval_s = interval_s
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self):
        cmd = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,power.draw,clocks.current.sm,clocks.current.memory,temperature.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(cmd, text=True, timeout=2).strip()
                parts = [float(x.strip()) for x in out.split(",")]
                if len(parts) == 7:
                    self.samples.append({
                        "gpu_util": parts[0],
                        "mem_util": parts[1],
                        "power_w": parts[2],
                        "sm_mhz": parts[3],
                        "mem_mhz": parts[4],
                        "temp_c": parts[5],
                        "mem_used_mib": parts[6],
                    })
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self):
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        if not self.samples:
            return {}
        res = {}
        for k in self.samples[0]:
            vals = [s[k] for s in self.samples]
            res[f"{k}_avg"] = round(statistics.mean(vals), 2)
            res[f"{k}_max"] = round(max(vals), 2)
        res["num_samples"] = len(self.samples)
        return res


async def send_streaming_request(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    ignore_eos: bool = True,
    use_completions: bool = False,
) -> dict[str, Any]:
    if use_completions:
        url = f"{base_url}/v1/completions"
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": ignore_eos,
        }
    else:
        url = f"{base_url}/v1/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": ignore_eos,
        }

    t_start = time.perf_counter()
    t_first = None
    t_last = None
    chunk_times: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    chunks_with_content = 0
    error = None

    try:
        async with session.post(url, json=payload) as resp:
            if resp.status != 200:
                text = await resp.text()
                return {"error": f"HTTP {resp.status}: {text[:300]}"}
            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if obj.get("usage"):
                    prompt_tokens = obj["usage"].get("prompt_tokens", prompt_tokens)
                    completion_tokens = obj["usage"].get("completion_tokens", completion_tokens)
                choices = obj.get("choices") or []
                if choices:
                    c0 = choices[0]
                    has_tok = False
                    if use_completions:
                        if c0.get("text"):
                            has_tok = True
                    else:
                        delta = c0.get("delta") or {}
                        if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                            has_tok = True
                    if has_tok:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        t_last = now
                        chunk_times.append(now)
                        chunks_with_content += 1
    except Exception as e:
        error = str(e)

    t_end = time.perf_counter()
    if error:
        return {"error": error}
    if t_first is None:
        t_first = t_end
    if t_last is None:
        t_last = t_end
    ttft = t_first - t_start
    decode_time = max(t_last - t_first, 1e-9)
    total_time = max(t_end - t_start, 1e-9)
    if completion_tokens == 0:
        completion_tokens = chunks_with_content
    decode_tps = (completion_tokens - 1) / decode_time if completion_tokens > 1 else 0.0
    e2e_tps = completion_tokens / total_time
    tpot_ms = (decode_time * 1000.0 / (completion_tokens - 1)) if completion_tokens > 1 else 0.0
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "chunks": chunks_with_content,
        "ttft_ms": ttft * 1000.0,
        "decode_time_s": decode_time,
        "total_time_s": total_time,
        "decode_tps": decode_tps,
        "e2e_tps": e2e_tps,
        "tpot_ms": tpot_ms,
    }


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


async def run_concurrency_level(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    concurrency: int,
    max_tokens: int,
    temperature: float,
    prompt_tokens_approx: int,
    prompts_override: list[tuple[str, str]] | None = None,
    req_id_offset: int = 0,
    use_completions: bool = False,
) -> dict[str, Any]:
    m_before = scrape_metrics(base_url)
    tel = GpuTelemetrySampler(0.25)
    tel.start()

    t0 = time.perf_counter()
    if prompts_override is not None:
        # Sequential runs for C=1 across multiple prompts
        results = []
        for name, p in prompts_override:
            r = await send_streaming_request(
                session, base_url, model, p, max_tokens, temperature, ignore_eos=True, use_completions=use_completions
            )
            r["prompt_name"] = name
            results.append(r)
    else:
        prompts = [
            make_unique_prompt(req_id_offset + i, approx_tokens=prompt_tokens_approx)
            for i in range(concurrency)
        ]
        tasks = [
            send_streaming_request(
                session, base_url, model, p, max_tokens, temperature, ignore_eos=True, use_completions=use_completions
            )
            for p in prompts
        ]
        results = await asyncio.gather(*tasks)
    wall_s = time.perf_counter() - t0

    gpu_tel = tel.stop()
    m_after = scrape_metrics(base_url)
    m_diff = diff_metrics(m_before, m_after)

    ok = [r for r in results if "error" not in r]
    errs = [r["error"] for r in results if "error" in r]
    tot_comp = sum(r["completion_tokens"] for r in ok)
    tot_prompt = sum(r["prompt_tokens"] for r in ok)
    ttfts = [r["ttft_ms"] for r in ok]
    decode_tpss = [r["decode_tps"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok]

    # Step latency estimate: for C=1 sequential, total decode time / total drafts
    avg_step_ms = None
    if concurrency == 1 and m_diff["drafts"] > 0:
        tot_dec_s = sum(r["decode_time_s"] for r in ok)
        avg_step_ms = round(tot_dec_s * 1000.0 / m_diff["drafts"], 3)
    elif concurrency == 1 and m_diff["drafts"] == 0 and tot_comp > 0:
        tot_dec_s = sum(r["decode_time_s"] for r in ok)
        avg_step_ms = round(tot_dec_s * 1000.0 / max(1, tot_comp - len(ok)), 3)

    summary = {
        "concurrency": concurrency,
        "num_requests": len(results),
        "num_ok": len(ok),
        "num_errors": len(errs),
        "errors_sample": errs[:3],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "wall_time_s": round(wall_s, 3),
        "total_prompt_tokens": tot_prompt,
        "total_completion_tokens": tot_comp,
        "agg_output_tps": round(tot_comp / wall_s, 2) if wall_s > 0 else 0.0,
        "agg_total_tps": round((tot_comp + tot_prompt) / wall_s, 2) if wall_s > 0 else 0.0,
        "per_req_decode_tps_avg": round(statistics.mean(decode_tpss), 2) if decode_tpss else 0.0,
        "per_req_decode_tps_max": round(max(decode_tpss), 2) if decode_tpss else 0.0,
        "per_req_decode_tps_min": round(min(decode_tpss), 2) if decode_tpss else 0.0,
        "tpot_ms_avg": round(statistics.mean(tpots), 3) if tpots else 0.0,
        "tpot_ms_p50": round(pct(tpots, 50), 3),
        "ttft_ms_avg": round(statistics.mean(ttfts), 2) if ttfts else 0.0,
        "ttft_ms_p50": round(pct(ttfts, 50), 2),
        "ttft_ms_p95": round(pct(ttfts, 95), 2),
        "ttft_ms_max": round(max(ttfts), 2) if ttfts else 0.0,
        "avg_step_ms": avg_step_ms,
        "spec_metrics": m_diff,
        "gpu_telemetry": gpu_tel,
    }
    if prompts_override is not None:
        summary["per_prompt"] = [
            {
                "name": r.get("prompt_name"),
                "prompt_tokens": r.get("prompt_tokens"),
                "completion_tokens": r.get("completion_tokens"),
                "ttft_ms": round(r.get("ttft_ms", 0), 2),
                "decode_tps": round(r.get("decode_tps", 0), 2),
                "tpot_ms": round(r.get("tpot_ms", 0), 3),
            }
            for r in ok
        ]
    return summary


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="Experiment tag name")
    ap.add_argument("--base-url", default=BASE_URL)
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--concurrencies", default="8,32,64,96,128,256")
    ap.add_argument("--prefill-lens", default="128,2048,8192")
    ap.add_argument("--skip-temp1", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    connector = aiohttp.TCPConnector(limit=512, force_close=False)
    timeout = aiohttp.ClientTimeout(total=600)

    report: dict[str, Any] = {
        "tag": args.tag,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "model": args.model,
        "max_tokens": args.max_tokens,
        "runs": {},
    }

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        # Warmup
        print(f"[{args.tag}] Running warmup...", flush=True)
        for i in range(2):
            await send_streaming_request(
                session, args.base_url, args.model, f"Warmup #{i}: Explain CUDA graphs briefly.", 64, 0.0, True
            )

        # 1. C=1 greedy (temp=0.0) across 3 fixed prompts
        print(f"[{args.tag}] Running C=1 (temp=0.0, 3 fixed prompts, max_tokens={args.max_tokens})...", flush=True)
        r_c1_t0 = await run_concurrency_level(
            session, args.base_url, args.model, 1, args.max_tokens, 0.0, 128, prompts_override=C1_PROMPTS
        )
        report["runs"]["C1_temp0"] = r_c1_t0
        print(
            f"  C=1(t=0): avg={r_c1_t0['per_req_decode_tps_avg']} tok/s, peak={r_c1_t0['per_req_decode_tps_max']} tok/s, "
            f"TTFT={r_c1_t0['ttft_ms_avg']}ms, step={r_c1_t0['avg_step_ms']}ms, "
            f"acc_len={r_c1_t0['spec_metrics']['mean_acceptance_length']}, pwr={r_c1_t0['gpu_telemetry'].get('power_w_avg')}W",
            flush=True,
        )

        # 2. C=1 temp=1.0 (matches default generation_config)
        if not args.skip_temp1:
            print(f"[{args.tag}] Running C=1 (temp=1.0, 3 fixed prompts, max_tokens={args.max_tokens})...", flush=True)
            r_c1_t1 = await run_concurrency_level(
                session, args.base_url, args.model, 1, args.max_tokens, 1.0, 128, prompts_override=C1_PROMPTS
            )
            report["runs"]["C1_temp1"] = r_c1_t1
            print(
                f"  C=1(t=1): avg={r_c1_t1['per_req_decode_tps_avg']} tok/s, peak={r_c1_t1['per_req_decode_tps_max']} tok/s, "
                f"TTFT={r_c1_t1['ttft_ms_avg']}ms, step={r_c1_t1['avg_step_ms']}ms, "
                f"acc_len={r_c1_t1['spec_metrics']['mean_acceptance_length']}",
                flush=True,
            )

        # 3. Prefill / TTFT sweep (C=1, max_tokens=32, unique prompts)
        if args.prefill_lens:
            prefill_results = {}
            base_id = int(time.time()) % 100000
            for idx, plen in enumerate([int(x) for x in args.prefill_lens.split(",") if x.strip()]):
                p = make_unique_prompt(base_id + 9000 + idx, approx_tokens=plen)
                r = await send_streaming_request(
                    session, args.base_url, args.model, p, 32, 0.0, True
                )
                ptoks = r.get("prompt_tokens", 0)
                ttft_ms = r.get("ttft_ms", 0)
                prefill_tps = (ptoks / (ttft_ms / 1000.0)) if ttft_ms > 0 else 0.0
                prefill_results[str(plen)] = {
                    "actual_prompt_tokens": ptoks,
                    "ttft_ms": round(ttft_ms, 2),
                    "prefill_tps": round(prefill_tps, 1),
                    "decode_tps": round(r.get("decode_tps", 0), 2),
                }
                print(
                    f"  Prefill ~{plen} (actual={ptoks}): TTFT={ttft_ms:.1f}ms, prefill={prefill_tps:.1f} tok/s",
                    flush=True,
                )
            report["runs"]["prefill_sweep"] = prefill_results

        # 4. Multi-concurrency sweep
        req_offset = (int(time.time()) % 10000) * 100
        if args.concurrencies:
            for c in [int(x) for x in args.concurrencies.split(",") if x.strip()]:
                print(f"[{args.tag}] Running C={c} (max_tokens={args.max_tokens})...", flush=True)
                rc = await run_concurrency_level(
                    session, args.base_url, args.model, c, args.max_tokens, 0.0, 128, req_id_offset=req_offset
                )
                req_offset += c + 10
                report["runs"][f"C{c}"] = rc
                print(
                    f"  C={c:3d}: agg={rc['agg_output_tps']:7.1f} tok/s | per_req={rc['per_req_decode_tps_avg']:6.1f} tok/s | "
                    f"TTFT avg={rc['ttft_ms_avg']:7.1f}ms p95={rc['ttft_ms_p95']:7.1f}ms | "
                    f"acc={rc['spec_metrics']['mean_acceptance_length']:.2f} | "
                    f"pwr={rc['gpu_telemetry'].get('power_w_avg')}W | ok={rc['num_ok']}/{rc['num_requests']}",
                    flush=True,
                )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[{args.tag}] Saved report to {args.output}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
