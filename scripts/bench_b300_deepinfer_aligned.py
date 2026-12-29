#!/usr/bin/env python3
"""
DeepInfer-Aligned Steady-State Prefill, Decode, and Deterministic Decode-PPL Benchmark on 1x B300 (SM103).

Mirrors deepseek-ai/DeepInfer's `examples/benchmark.py` + `examples/sweep/` + `offline_decode_ppl.json`:
  1. Prefill Sweep (`prefill_batch_size` in [2048, 4096, 8192, 16384, 32768]):
     Uses SGLang's native `/generate` with pre-tokenized unique `input_ids` (zero HTTP tokenizer tax,
     zero Radix prefix cache hits) and `max_new_tokens=1`, measuring true steady-state
     `Non-cached Input Throughput (tokens/s/GPU)` vs `Latency (ms / prefill step)` across multiple clean steps.
  2. Full-Batch Steady-State Decode Sweep (`decode_num_requests` in [1, 8, 16, 32, 64, 128, 192, 256]):
     Uses `/generate` with `ignore_eos=True` and identical `max_new_tokens=256` (eliminating early-finish
     wave tail) + SGLang server `Decode batch` log telemetry to record:
       - `per_user_tps` (tokens/s/user)
       - `output_tps_per_gpu` (tokens/s/GPU) — both full-batch wall & steady-state server peak
       - `avg_sps` (steps/s) & `accept_len` (measured tau) & `tpot_ms`
  3. Deterministic Decode PPL Regression Fingerprint & Structured JSON Output Verification:
     Matches DeepInfer's `offline_decode_ppl.json` (`exp(-mean(generated token logprobs))` at temp=0,
     verifying repeatability across 2 replays + JSON schema structured output + normal EOS).

Strictly isolated on GPU_ID (default 3) & PORT (default 18003) with process-group-only teardown.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import aiohttp

WORK = "/root/xxsyang/qwen4_b300_perf"
PYTHON = f"{WORK}/venv_sglang/bin/python"
NVFP4_MODEL = f"{WORK}/models/qwen4-35b-a3b-nvfp4"
DFLASH_MODEL = f"{WORK}/models/qwen4-35b-a3b-dflash2-incoai"
GPU_ID = os.environ.get("GPU_ID", "3")
PORT = int(os.environ.get("PORT", "18003"))
BASE_URL = f"http://127.0.0.1:{PORT}"

COMMON_FLAGS = [
    "--served-model-name", "qwen4-35b-a3b-fp8-abliterated",
    "--host", "127.0.0.1",
    "--port", str(PORT),
    "--trust-remote-code",
    "--tp-size", "1",
    "--mm-attention-backend", "sdpa",
    "--reasoning-parser", "qwen4",
    "--tool-call-parser", "qwen4",
    "--enable-cache-report",
    "--no-ple-offload-embedding",
    "--moe-runner-backend", "flashinfer_cutedsl",
    "--qsa-indexer-dtype", "fp8_e4m3",
    "--kv-cache-dtype", "bf16",
    "--speculative-algorithm", "DFLASH",
    "--speculative-draft-model-path", DFLASH_MODEL,
    "--speculative-dflash-block-size", "8",
    "--speculative-draft-kv-cache-dtype", "bf16",
    "--speculative-draft-attention-backend", "triton",
    "--speculative-use-block-verification",
    "--log-level", "info",
]

PROFILES = {
    "O8b_champion": {
        "env": {
            "SGLANG_B300_HYBRID_NOSWAP_MOE": "1",
            "SGLANG_B300_HYBRID_NOSWAP_MOE_MIN_TOKENS": "4096",
            "SGLANG_FLASHINFER_AUTOTUNE_EXTEND": "1",
        },
        "flags": [
            "--chunked-prefill-size", "16384",
            "--max-prefill-tokens", "32768",
            "--mem-fraction-static", "0.68",
            "--cuda-graph-max-bs-decode", "256",
            "--max-running-requests", "256",
            "--linear-attn-prefill-backend", "flashinfer",
            "--linear-attn-decode-backend", "flashinfer",
            "--linear-attn-verify-backend", "triton",
            "--enable-linear-replayssm-spec",
            "--mamba-backend", "flashinfer",
            "--mamba-ssm-dtype", "bfloat16",
        ],
        "decode_cs": [1, 8, 16, 32, 64, 128, 192, 256],
        "prefill_bs": [2048, 4096, 8192, 16384, 32768],
        "run_ppl": True,
    },
    "A9_baseline": {
        "env": {
            "SGLANG_B300_HYBRID_NOSWAP_MOE": "0",
            "SGLANG_FLASHINFER_AUTOTUNE_EXTEND": "0",
        },
        "flags": [
            "--chunked-prefill-size", "8192",
            "--max-prefill-tokens", "32768",
            "--mem-fraction-static", "0.85",
            "--cuda-graph-max-bs-decode", "128",
            "--max-running-requests", "128",
            "--linear-attn-prefill-backend", "flashinfer",
            "--linear-attn-decode-backend", "flashinfer",
            "--mamba-backend", "flashinfer",
            "--mamba-ssm-dtype", "bfloat16",
        ],
        "decode_cs": [1, 8, 16, 32, 64, 128],
        "prefill_bs": [2048, 4096, 8192, 16384, 32768],
        "run_ppl": False,
    },
}


def kill_server(proc=None):
    if proc is not None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
    subprocess.run(
        f"pkill -9 -f 'sglang\\.launch_server.*--port {PORT}' 2>/dev/null || true",
        shell=True,
    )
    time.sleep(3)


def wait_health(proc, timeout_s=420) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            print(f"  [ERROR] Server exited rc={proc.returncode}", flush=True)
            return False
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                if r.status == 200:
                    print(f"  [OK] Server ready in {time.time() - t0:.1f}s", flush=True)
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def make_unique_ids(length: int, seed: int) -> list[int]:
    # Non-special safe token IDs [1000, 50000), unique first 64 tokens so Radix cache never hits
    base = [1000 + ((seed * 10007 + i * 7919) % 40000) for i in range(64)]
    body_len = max(0, length - 64)
    # Deterministic non-repeating pattern across seeds
    step = 97 + (seed % 89)
    body = [5000 + ((seed * 131 + i * step) % 45000) for i in range(body_len)]
    return (base + body)[:length]


async def post_generate(session: aiohttp.ClientSession, payload: dict) -> dict:
    t0 = time.perf_counter()
    async with session.post(f"{BASE_URL}/generate", json=payload) as r:
        data = await r.json()
    t1 = time.perf_counter()
    data["_client_ms"] = (t1 - t0) * 1000.0
    return data


async def run_prefill_sweep(prefill_bs: list[int], tag: str) -> list[dict]:
    """
    DeepInfer-aligned Non-cached Prefill Sweep:
    For each prefill_batch_size B in [2048..32768], sends 5 unique non-cached prefill steps
    (using 1..N concurrent 4096-tok chunks or single B-tok prompt, max_new_tokens=1).
    Drops first 2 warmup steps and averages the next 4 clean steps (single-request exact B tokens).
    Also tests steady-state pipelined throughput with 4 sequential unique requests.
    """
    results = []
    timeout = aiohttp.ClientTimeout(total=300)
    seed_counter = 1000
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # Global warmup
        await post_generate(session, {
            "input_ids": make_unique_ids(2048, 1),
            "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
        })
        for bs in prefill_bs:
            # 1 warmup + 4 timed unique non-cached single-step prefills of exact length `bs`
            lat_ms_list = []
            cached_list = []
            prompt_toks_list = []
            for rep in range(5):
                seed_counter += 1
                ids = make_unique_ids(bs, seed_counter)
                res = await post_generate(session, {
                    "input_ids": ids,
                    "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
                })
                meta = res.get("meta_info", {})
                e2e_ms = res["_client_ms"]
                # SGLang meta_info.e2e_latency is server-side seconds (excludes client HTTP overhead)
                srv_ms = meta.get("e2e_latency", e2e_ms / 1000.0) * 1000.0
                if rep >= 1:
                    lat_ms_list.append(srv_ms)
                    cached_list.append(meta.get("cached_tokens", 0))
                    prompt_toks_list.append(meta.get("prompt_tokens", bs))

            # Also measure pipelined steady-state (6 concurrent unique non-cached requests of length bs)
            # This matches DeepInfer's continuous chunked prefill window with zero inter-step idle bubble!
            pipe_n = 6 if bs <= 16384 else 4
            pipe_tasks = []
            t_p0 = time.perf_counter()
            for _ in range(pipe_n):
                seed_counter += 1
                pipe_tasks.append(post_generate(session, {
                    "input_ids": make_unique_ids(bs, seed_counter),
                    "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
                }))
            pipe_out = await asyncio.gather(*pipe_tasks)
            t_p1 = time.perf_counter()
            pipe_wall_s = t_p1 - t_p0
            pipe_toks = sum(x.get("meta_info", {}).get("prompt_tokens", bs) for x in pipe_out)
            pipe_cached = sum(x.get("meta_info", {}).get("cached_tokens", 0) for x in pipe_out)
            pipe_step_ms = (pipe_wall_s / pipe_n) * 1000.0
            pipe_tps = (pipe_toks - pipe_cached) / pipe_wall_s

            avg_srv_ms = sum(lat_ms_list) / len(lat_ms_list)
            min_srv_ms = min(lat_ms_list)
            avg_toks = sum(prompt_toks_list) / len(prompt_toks_list)
            single_tps = avg_toks / (avg_srv_ms / 1000.0)

            rec = {
                "tag": tag,
                "mode": "prefill",
                "model_name": "Qwen4-35B-A3B-NVFP4",
                "tp_size": 1,
                "ep_size": 1,
                "prefill_batch_size": bs,
                "single_step_latency_ms": round(avg_srv_ms, 2),
                "single_step_min_ms": round(min_srv_ms, 2),
                "single_step_tps_per_gpu": round(single_tps, 1),
                "pipelined_steps": pipe_n,
                "pipelined_step_latency_ms": round(pipe_step_ms, 2),
                "prefill_tokens_per_s_per_gpu": round(pipe_tps, 1),
                "cached_tokens": int(pipe_cached),
            }
            results.append(rec)
            print(
                f"  [PREFILL B={bs:5d}] single={avg_srv_ms:6.2f}ms ({single_tps:7.0f} tok/s) | "
                f"pipelined({pipe_n})={pipe_step_ms:6.2f}ms ({pipe_tps:7.0f} tok/s/GPU) cached={pipe_cached}",
                flush=True,
            )
    return results


def parse_decode_log_window(log_path: str, start_offset: int, expected_c: int) -> dict:
    """Parse SGLang 'Decode batch' lines written during this concurrency window."""
    with open(log_path, "r", errors="replace") as f:
        f.seek(start_offset)
        text = f.read()
    pat = re.compile(
        r"Decode batch, #running-req: (\d+),.*?accept len: ([0-9.]+), accept rate: ([0-9.]+),.*?gen throughput \(token/s\): ([0-9.]+)"
    )
    rows = []
    for m in pat.finditer(text):
        req = int(m.group(1))
        al = float(m.group(2))
        ar = float(m.group(3))
        tps = float(m.group(4))
        rows.append((req, al, ar, tps))
    # Filter full-batch rows (>= 90% of expected_c)
    full = [r for r in rows if r[0] >= max(1, int(expected_c * 0.90))]
    if not full:
        full = rows
    if not full:
        return {"n_samples": 0}
    # Peak and steady-state mean (excluding first ramp-up sample if >=3 samples)
    steady = full[1:] if len(full) >= 3 else full
    peak_tps = max(r[3] for r in full)
    steady_tps = sum(r[3] for r in steady) / len(steady)
    mean_al = sum(r[1] for r in steady) / len(steady)
    mean_req = sum(r[0] for r in steady) / len(steady)
    # avg_SPS = steady_tps / (mean_req * mean_al)
    avg_sps = steady_tps / max(1e-6, mean_req * mean_al)
    # Per-user speed at steady state = avg_sps * mean_al
    per_user_steady = avg_sps * mean_al
    # Min/Max implied step_ms from full-batch samples
    step_ms_samples = [1000.0 * (r[0] * r[1]) / max(1e-6, r[3]) for r in steady if r[3] > 10.0]
    return {
        "n_samples": len(steady),
        "steady_gpu_tps": round(steady_tps, 1),
        "peak_gpu_tps": round(peak_tps, 1),
        "mean_accept_len": round(mean_al, 3),
        "steady_avg_sps": round(avg_sps, 2),
        "steady_per_user_tps": round(per_user_steady, 1),
        "steady_step_ms": round(1000.0 / avg_sps, 2) if avg_sps > 0 else None,
        "max_step_ms": round(max(step_ms_samples), 2) if step_ms_samples else None,
    }


async def run_decode_sweep(decode_cs: list[int], log_path: str, tag: str) -> list[dict]:
    """
    DeepInfer-aligned Full-Batch Steady-State Decode Sweep:
    Uses `/generate` with identical prompt length (~128 tok, shared prefix so prefill is instant),
    `max_new_tokens=256`, `ignore_eos=True`, `temperature=0.6` so all C requests stay active
    simultaneously for the entire decode window!
    """
    results = []
    timeout = aiohttp.ClientTimeout(total=300)
    # Use a real English technical prompt so DFlash2 acceptance length is realistic (~3.5-4.5)
    prompt_text = (
        "Explain in thorough technical detail how NVIDIA Blackwell SM103 Tensor Cores execute "
        "block-scaled NVFP4 matrix multiplication with TMEM accumulators, TMA multicast, and "
        "warp specialization, including step-by-step memory hierarchy analysis and CUDA code examples."
    )
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # Warmup shared prefix
        await post_generate(session, {
            "text": prompt_text,
            "sampling_params": {"max_new_tokens": 32, "temperature": 0.0, "ignore_eos": True},
        })
        for c in decode_cs:
            # Slightly longer generation for small C so server logs multiple clean steady-state intervals
            out_toks = 512 if c <= 16 else 384 if c <= 64 else 256
            start_off = os.path.getsize(log_path) if os.path.exists(log_path) else 0
            t0 = time.perf_counter()
            tasks = [
                post_generate(session, {
                    "text": f"[Req {i % 8}] " + prompt_text,
                    "sampling_params": {
                        "max_new_tokens": out_toks,
                        "temperature": 0.6,
                        "top_p": 0.95,
                        "ignore_eos": True,
                    },
                })
                for i in range(c)
            ]
            outs = await asyncio.gather(*tasks)
            wall_s = time.perf_counter() - t0
            tot_comp = sum(x.get("meta_info", {}).get("completion_tokens", out_toks) for x in outs)
            wall_gpu_tps = tot_comp / wall_s
            per_req_wall = [
                x.get("meta_info", {}).get("completion_tokens", out_toks) / max(1e-6, x.get("meta_info", {}).get("e2e_latency", wall_s))
                for x in outs
            ]
            per_user_wall = sum(per_req_wall) / len(per_req_wall)
            srv = parse_decode_log_window(log_path, start_off, c)

            # Use steady-state server telemetry when available (decoupled from prefill ramp), plus wall-time
            rec = {
                "tag": tag,
                "mode": "decode",
                "model_name": "Qwen4-35B-A3B-NVFP4",
                "tp_size": 1,
                "ep_size": 1,
                "decode_num_requests": c,
                "max_new_tokens": out_toks,
                "wall_s": round(wall_s, 3),
                "wall_gpu_tps": round(wall_gpu_tps, 1),
                "wall_per_user_tps": round(per_user_wall, 1),
                "decode_tokens_per_s_per_gpu": srv.get("steady_gpu_tps", round(wall_gpu_tps, 1)),
                "peak_tokens_per_s_per_gpu": srv.get("peak_gpu_tps", round(wall_gpu_tps, 1)),
                "per_user_tokens_per_s": srv.get("steady_per_user_tps", round(per_user_wall, 1)),
                "decode_avg_sps": srv.get("steady_avg_sps"),
                "decode_step_ms": srv.get("steady_step_ms"),
                "decode_max_step_ms": srv.get("max_step_ms"),
                "measured_accept_len": srv.get("mean_accept_len"),
                "srv_samples": srv.get("n_samples", 0),
            }
            results.append(rec)
            print(
                f"  [DECODE C={c:3d}] wall={wall_gpu_tps:7.1f} tok/s ({per_user_wall:5.1f}/u) | "
                f"steady={rec['decode_tokens_per_s_per_gpu']:7.1f} peak={rec['peak_tokens_per_s_per_gpu']:7.1f} tok/s/GPU | "
                f"user={rec['per_user_tokens_per_s']:5.1f} tok/s | SPS={rec['decode_avg_sps']} "
                f"step={rec['decode_step_ms']}ms max={rec['decode_max_step_ms']}ms tau={rec['measured_accept_len']}",
                flush=True,
            )
    return results


async def run_deterministic_ppl_and_structured(tag: str) -> dict:
    """
    DeepInfer-aligned Deterministic Decode PPL Regression Fingerprint & Structured Output Check:
    Computes exact `decode_ppl = exp(-mean(generated token logprobs))` across 3 fixed greedy samples
    (short math, code, and 16K long-context) and replays once to verify repeatability,
    plus a JSON-schema constrained structured output check with normal EOS verification.
    """
    samples = [
        (
            "short_math",
            "Compute exactly: (47*14 + 63*19 + 29*31) * 18 * (1 - 0.12) - 1250. Show brief steps and final number.",
            128,
        ),
        (
            "short_code",
            "Write a concise Python function `merge_intervals(intervals)` with O(n log n) time complexity and doctests.",
            128,
        ),
        (
            "long_16k_niah",
            "System telemetry archive:\n"
            + "".join(
                f"node_{i:04d}: gpu=B300_SM103 temp_c={40 + i % 30} bw_gbs={6800 + i % 250} err_code={i % 4}\n"
                for i in range(620)
            )
            + "SPECIAL_NEEDLE: node_0314 secret_checksum=948271\n"
            + "".join(
                f"node_{i:04d}: gpu=B300_SM103 temp_c={40 + i % 30} bw_gbs={6800 + i % 250} err_code={i % 4}\n"
                for i in range(620, 720)
            )
            + "\nQuestion: What is the exact secret_checksum of node_0314? Reply concisely.",
            128,
        ),
    ]
    ppl_report = {"tag": tag, "platform": "NVIDIA_B300_SM103", "samples": {}, "structured_output": {}}
    timeout = aiohttp.ClientTimeout(total=180)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for name, prompt, max_toks in samples:
            runs = []
            for rep in range(2):
                res = await post_generate(session, {
                    "text": prompt,
                    "sampling_params": {
                        "max_new_tokens": max_toks,
                        "temperature": 0.0,
                        "sampling_seed": 42,
                    },
                    "return_logprob": True,
                })
                meta = res.get("meta_info", {})
                lps = [item[0] for item in meta.get("output_token_logprobs", []) if item and item[0] is not None]
                ppl = math.exp(-sum(lps) / len(lps)) if lps else None
                runs.append({
                    "prompt_tokens": meta.get("prompt_tokens"),
                    "completion_tokens": meta.get("completion_tokens"),
                    "decode_ppl": round(ppl, 6) if ppl is not None else None,
                    "finish_reason": meta.get("finish_reason", {}).get("type") if isinstance(meta.get("finish_reason"), dict) else meta.get("finish_reason"),
                    "text_sha16": hex(abs(hash(res.get("text", ""))))[:16],
                    "text_head": res.get("text", "")[:120],
                })
            exact_match = (runs[0]["decode_ppl"] == runs[1]["decode_ppl"]) and (runs[0]["completion_tokens"] == runs[1]["completion_tokens"])
            ppl_report["samples"][name] = {
                "run0": runs[0],
                "run1": runs[1],
                "deterministic_replay_match": exact_match,
                "ppl_abs_diff": round(abs((runs[0]["decode_ppl"] or 0) - (runs[1]["decode_ppl"] or 0)), 6),
            }
            print(
                f"  [PPL {name:14s}] pt={runs[0]['prompt_tokens']} ct={runs[0]['completion_tokens']} "
                f"ppl={runs[0]['decode_ppl']} replay_match={exact_match} diff={ppl_report['samples'][name]['ppl_abs_diff']}",
                flush=True,
            )

        # Structured JSON Schema output check (aligned with DeepInfer `--check_structured_output`)
        schema = json.dumps({
            "type": "object",
            "properties": {
                "gpu": {"type": "string"},
                "sm_arch": {"type": "integer"},
                "hbm_gb": {"type": "integer"},
                "verified": {"type": "boolean"},
            },
            "required": ["gpu", "sm_arch", "hbm_gb", "verified"],
            "additionalProperties": False,
        })
        so_res = await post_generate(session, {
            "text": "Output a JSON object describing NVIDIA B300 (SM103, 275 GB HBM3e, verified=true).",
            "sampling_params": {
                "max_new_tokens": 128,
                "temperature": 0.0,
                "json_schema": schema,
            },
        })
        so_txt = so_res.get("text", "").strip()
        so_meta = so_res.get("meta_info", {})
        so_finish = so_meta.get("finish_reason", {}).get("type") if isinstance(so_meta.get("finish_reason"), dict) else so_meta.get("finish_reason")
        try:
            parsed = json.loads(so_txt)
            schema_ok = all(k in parsed for k in ("gpu", "sm_arch", "hbm_gb", "verified"))
        except Exception as e:
            parsed = str(e)
            schema_ok = False
        ppl_report["structured_output"] = {
            "json_valid_and_schema_ok": schema_ok,
            "finish_reason": so_finish,
            "raw_output": so_txt,
            "parsed": parsed,
        }
        print(f"  [STRUCTURED JSON] ok={schema_ok} finish={so_finish} raw={so_txt}", flush=True)
    return ppl_report


def run_profile(name: str):
    cfg = PROFILES[name]
    log_path = f"{WORK}/logs/srv_deepinfer_{name}.log"
    print(f"\n============================================================", flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] DeepInfer-Aligned Sweep: {name} (GPU {GPU_ID}, port {PORT})", flush=True)
    print(f"============================================================", flush=True)
    kill_server()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = GPU_ID
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["SGLANG_CACHE_DIR"] = f"{WORK}/.cache/sglang"
    env["FLASHINFER_WORKSPACE_BASE"] = f"{WORK}/.cache/flashinfer"
    env["TRITON_CACHE_DIR"] = f"{WORK}/.cache/triton"
    for k, v in cfg["env"].items():
        env[k] = str(v)

    cmd = [PYTHON, "-m", "sglang.launch_server", "--model-path", NVFP4_MODEL] + COMMON_FLAGS + cfg["flags"]
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        if not wait_health(proc):
            return
        pre = asyncio.run(run_prefill_sweep(cfg["prefill_bs"], name))
        dec = asyncio.run(run_decode_sweep(cfg["decode_cs"], log_path, name))
        ppl = asyncio.run(run_deterministic_ppl_and_structured(name)) if cfg["run_ppl"] else None

        res_dir = Path(WORK) / "results"
        with (res_dir / f"deepinfer_prefill_{name}.jsonl").open("w") as f:
            for r in pre:
                f.write(json.dumps(r) + "\n")
        with (res_dir / f"deepinfer_decode_{name}.jsonl").open("w") as f:
            for r in dec:
                f.write(json.dumps(r) + "\n")
        if ppl is not None:
            (res_dir / f"offline_decode_ppl_{name}.json").write_text(json.dumps(ppl, indent=2))
        print(f"SAVED deepinfer_{{prefill,decode}}_{name}.jsonl", flush=True)
    finally:
        kill_server(proc)


if __name__ == "__main__":
    targets = sys.argv[1:] or ["O8b_champion", "A9_baseline"]
    for t in targets:
        run_profile(t)
