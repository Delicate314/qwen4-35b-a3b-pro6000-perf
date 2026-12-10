#!/usr/bin/env python3
"""
Capture Nsight Systems (nsys) kernel-level timelines for Qwen4-35B-A3B baseline
at C=1 and C=64 using vLLM's cudaProfilerApi (/start_profile / /stop_profile)
with --cuda-graph-trace=node so every kernel inside CUDA graphs is attributed.
"""
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

import aiohttp

os.makedirs("/content/profiles", exist_ok=True)
BASE_URL = "http://127.0.0.1:8000"
MODEL = "qwen4-35b-a3b-fp8-abliterated"


def post_empty(path: str):
    req = urllib.request.Request(f"{BASE_URL}{path}", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, r.read().decode("utf-8", errors="replace")


def wait_health(timeout_s: int = 300):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


async def send_req(session, prompt, max_tokens):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
    }
    async with session.post(f"{BASE_URL}/v1/chat/completions", json=payload) as resp:
        return await resp.text()


async def drive_workloads():
    connector = aiohttp.TCPConnector(limit=128)
    timeout = aiohttp.ClientTimeout(total=300)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        # Warmup C=1 and C=64 so all JIT/caches are warm before profiling
        print("[profile] Warming up C=1 and C=64...", flush=True)
        await send_req(session, "Explain GPU memory bandwidth.", 64)
        await asyncio.gather(*[send_req(session, f"Warmup req {i}: explain transformers.", 32) for i in range(64)])
        await asyncio.sleep(1.0)

        # Capture 1: C=1 steady-state decode (~256 tokens -> ~95 MTP steps)
        print("[profile] Capture 1: C=1 starting...", flush=True)
        print("  start_profile:", post_empty("/start_profile"), flush=True)
        t0 = time.perf_counter()
        await send_req(
            session,
            "Write a comprehensive technical guide comparing Hopper SM90 and Blackwell SM120 memory hierarchies.",
            256,
        )
        t1 = time.perf_counter()
        print("  stop_profile:", post_empty("/stop_profile"), f"(elapsed {t1-t0:.2f}s)", flush=True)
        await asyncio.sleep(1.5)

        # Capture 2: C=64 steady-state decode (window inside C=64 burst)
        print("[profile] Capture 2: C=64 launching 64 reqs...", flush=True)
        tasks = [
            asyncio.create_task(
                send_req(
                    session,
                    f"Unique req {i}: analyze Mixture-of-Experts routing, KV cache quantization, and roofline bottlenecks.",
                    256,
                )
            )
            for i in range(64)
        ]
        # Wait 1.0s so prefill finishes and steady-state decode is running
        await asyncio.sleep(1.0)
        print("  start_profile (C=64 steady decode):", post_empty("/start_profile"), flush=True)
        await asyncio.sleep(2.5)
        print("  stop_profile (C=64 steady decode):", post_empty("/stop_profile"), flush=True)
        await asyncio.gather(*tasks)
        print("[profile] C=64 finished.", flush=True)


def main():
    # Clean old profiles
    subprocess.run("rm -f /content/profiles/baseline_nsys*", shell=True)
    # Build nsys command wrapping baseline vLLM with cuda profiler enabled
    env = os.environ.copy()
    env["VLLM_ENGINE_READY_TIMEOUT_S"] = "3600"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    cmd = [
        "nsys", "profile",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=repeat",
        "--trace=cuda,nvtx,cublas",
        "--cuda-graph-trace=node",
        "--force-overwrite=true",
        "-o", "/content/profiles/baseline_nsys",
        "vllm", "serve", "/content/models/qwen4-35b-a3b-fp8-abliterated",
        "--served-model-name", MODEL,
        "--host", "0.0.0.0",
        "--port", "8000",
        "--trust-remote-code",
        "--enable-prefix-caching",
        "--tensor-parallel-size", "1",
        "--max-model-len", "auto",
        "--disable-flashinfer-autotune",
        "--kv-cache-dtype", "nvfp4",
        "--attention-config.indexer_kv_dtype", "fp8",
        "--mm-encoder-attn-backend", "TORCH_SDPA",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen4",
        "--reasoning-parser", "qwen4",
        "--speculative-config", '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}',
        "--profiler-config", '{"profiler":"cuda"}',
    ]

    log_f = open("/content/profiles/vllm_nsys.log", "w")
    print("[profile] Starting vLLM under nsys...", flush=True)
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)
    try:
        if not wait_health(300):
            print("[profile] ERROR: vLLM did not become healthy in time!", flush=True)
            sys.exit(1)
        print("[profile] vLLM healthy! Driving workloads...", flush=True)
        asyncio.run(drive_workloads())
    finally:
        print("[profile] Stopping vLLM cleanly so nsys flushes reports...", flush=True)
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
            proc.wait(timeout=45)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=20)
            except Exception:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        log_f.close()

    subprocess.run("ls -lh /content/profiles/", shell=True)


if __name__ == "__main__":
    main()
