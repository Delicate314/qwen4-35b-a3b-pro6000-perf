#!/usr/bin/env python3
"""
Capture live Nsight Systems (--cuda-graph-trace=node) kernel breakdowns on
B300 SGLang A9 (NVFP4 flashinfer_cutedsl + GPU PLE + FlashInfer GDN BF16 + DFlash2)
across 4 real serving regimes:
  1. C=1 Decode (DFlash2 M=8)
  2. C=32 Decode (DFlash2 M=256)
  3. C=128 Decode (DFlash2 M=1024)
  4. 15.3K Cold Prefill (chunked_prefill_size=8192 -> compute-bound!)
Exports all 4 traces to SQLite and extracts exact per-kernel ms/step, avg_us,
and operator category shares.
"""
import asyncio
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
import urllib.request
import aiohttp

WORK = "/root/xxsyang/qwen4_b300_perf"
PYTHON = f"{WORK}/venv_sglang/bin/python"
MODEL = f"{WORK}/models/qwen4-35b-a3b-nvfp4"
DRAFT = f"{WORK}/models/qwen4-35b-a3b-dflash2-incoai"
PROF_DIR = f"{WORK}/profiles"
PORT = 18000
BASE = f"http://127.0.0.1:{PORT}"
SERVED = "qwen4-35b-a3b-fp8-abliterated"

LONG_PREFIX = (
    "You are an expert systems performance engineer reviewing a telemetry log. "
    "Use exact numbers from the log. Telemetry entries:\n"
    + "\n".join(
        f"node_{i:04d}: gpu=B300_SXM6_SM103 temp_c={40 + (i % 25)} "
        f"bw_gbs={6500 + (i * 13 % 500)} err_code={(i * 17) % 97}"
        for i in range(380)
    )
    + "\nSpecial needle: node_0314 has secret_checksum=948271.\n"
)

CONC_PROMPTS = [
    "Write a detailed derivation of the Cooley-Tukey FFT algorithm and implement it in Python with complexity proof.",
    "Explain NVIDIA Blackwell Ultra tcgen05, TMEM, TMA, and block-scaled NVFP4 GEMM warp specialization in detail.",
    "Implement a lock-free MPMC ring buffer and work-stealing thread pool in modern C++20.",
    "Prove that there are infinitely many primes congruent to 3 mod 4 and analyze Dirichlet's theorem.",
]


def http_post(path, payload=None, timeout=60, admin=False):
    data = json.dumps(payload or {}).encode()
    headers = {"Content-Type": "application/json"}
    if admin:
        headers["Authorization"] = "Bearer sglprof123"
    req = urllib.request.Request(f"{BASE}{path}", data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", errors="replace")


def kill_server(proc=None):
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
    subprocess.run(f"pkill -9 -f 'sglang\\.launch_server.*--port {PORT}' 2>/dev/null || true", shell=True)
    subprocess.run("pkill -9 -f 'sglang::scheduler' 2>/dev/null || true", shell=True)
    time.sleep(2)


def wait_health(proc, timeout_s=360):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{BASE}/health", timeout=2) as r:
                if r.status == 200:
                    print(f"[OK] Server ready in {time.time()-t0:.1f}s", flush=True)
                    return
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("Server startup timeout")


async def fire_batch(concurrency, max_tokens=200, salt="b"):
    async def one(session, i):
        payload = {
            "model": SERVED,
            "messages": [{"role": "user", "content": f"[{salt}-{i}-{int(time.time()*1000)%10000}] {CONC_PROMPTS[i % len(CONC_PROMPTS)]}"}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": False,
        }
        async with session.post(f"{BASE}/v1/chat/completions", json=payload) as resp:
            return await resp.json()

    conn = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=180)
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:
        return await asyncio.gather(*[one(session, i) for i in range(concurrency)])


async def capture_conc_decode(label, concurrency, num_steps=15, wait_before_s=0.35):
    print(f"\n=== Capturing {label} (C={concurrency}, num_steps={num_steps}) ===", flush=True)
    task = asyncio.create_task(fire_batch(concurrency, max_tokens=220, salt=label))
    await asyncio.sleep(wait_before_s)
    http_post("/start_profile", {"activities": ["CUDA_PROFILER"], "num_steps": num_steps}, admin=True)
    res = await task
    await asyncio.sleep(0.5)
    print(f"  [{label}] completed {len(res)} reqs", flush=True)


def capture_cold_prefill(label="prefill_15k", num_steps=4):
    print(f"\n=== Capturing {label} (15.3K cold prefill, num_steps={num_steps}) ===", flush=True)
    salt = f"COLD-SALT-{int(time.time()*1000)}"
    payload = {
        "model": SERVED,
        "messages": [
            {"role": "system", "content": f"[{salt}]\n" + LONG_PREFIX},
            {"role": "user", "content": "What is node_0314 secret_checksum?"},
        ],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": False,
    }
    http_post("/start_profile", {"activities": ["CUDA_PROFILER"], "num_steps": num_steps}, admin=True)
    t0 = time.perf_counter()
    st, body = http_post("/v1/chat/completions", payload, timeout=120)
    dt = (time.perf_counter() - t0) * 1000.0
    obj = json.loads(body)
    u = obj.get("usage", {})
    print(f"  [{label}] status={st} dt={dt:.1f}ms usage={u}", flush=True)
    time.sleep(0.5)


def categorize(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ["moe", "grouped_gemm", "blockscaled_contiguous", "finalize_fusion", "topk", "routing", "fp4_quant", "swiglu", "act_and_mul", "ep_"]):
        return "MoE_NVFP4_and_Routing"
    if any(k in n for k in ["delta_rule", "gdn", "mamba", "conv1d", "causal_conv", "chunk_"]):
        return "GDN_LinearAttn_and_Conv"
    if any(k in n for k in ["qsa", "flash_fwd", "fmha", "mha", "paged", "mla", "tilelang", "kernel_kernel", "radix_topk", "compact_kv", "batchprefill", "attention"]):
        return "QSA_SparseAttn_and_Indexer"
    if any(k in n for k in ["hc_", "hyper", "mix_persistent", "combine"]):
        return "HyperConnections"
    if any(k in n for k in ["gemm", "nvjet", "cutlass", "cublas", "gemv", "splitk", "bf16_gemm", "sm100", "sm103"]):
        return "Dense_BF16_GEMM"
    if any(k in n for k in ["ple", "ngram"]):
        return "PLE_Ngram"
    if any(k in n for k in ["rmsnorm", "layer_norm", "norm", "rope"]):
        return "Norm_and_RoPE"
    if any(k in n for k in ["dflash", "selector", "sample", "argmax", "verify", "draft"]):
        return "DFlash2_Draft_and_Sample"
    return "Elementwise_Copy_Other"


def analyze_sqlite(rep_path: str, label: str) -> dict:
    sq = rep_path.replace(".nsys-rep", ".sqlite")
    subprocess.run(["nsys", "export", "--type=sqlite", "--force-overwrite=true", "-o", sq, rep_path], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    con = sqlite3.connect(sq)
    cur = con.cursor()
    rows = cur.execute("""
        SELECT s.value, k.start, k.end
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.shortName = s.id
        ORDER BY k.start
    """).fetchall()
    con.close()
    if not rows:
        return {"label": label, "empty": True}

    t_min = rows[0][1]
    t_max = max(r[2] for r in rows)
    span_ms = (t_max - t_min) / 1e6

    # Merge busy intervals
    intervals = sorted((r[1], r[2]) for r in rows)
    merged = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    busy_ms = sum(e - s for s, e in merged) / 1e6

    by_kern = {}
    by_cat = {}
    total_kern_ms = 0.0
    for name, s, e in rows:
        dur_ms = (e - s) / 1e6
        total_kern_ms += dur_ms
        ent = by_kern.setdefault(name, {"name": name, "count": 0, "ms": 0.0, "cat": categorize(name)})
        ent["count"] += 1
        ent["ms"] += dur_ms
        by_cat[ent["cat"]] = by_cat.get(ent["cat"], 0.0) + dur_ms

    top_k = sorted(by_kern.values(), key=lambda x: x["ms"], reverse=True)[:35]
    for k in top_k:
        k["ms"] = round(k["ms"], 3)
        k["avg_us"] = round(k["ms"] * 1000.0 / k["count"], 2)
        k["pct"] = round(k["ms"] / max(total_kern_ms, 1e-6) * 100.0, 2)

    cats = [
        {"category": c, "ms": round(m, 3), "pct": round(m / max(total_kern_ms, 1e-6) * 100.0, 2)}
        for c, m in sorted(by_cat.items(), key=lambda x: x[1], reverse=True)
    ]
    return {
        "label": label,
        "rep_path": rep_path,
        "span_ms": round(span_ms, 3),
        "busy_ms": round(busy_ms, 3),
        "busy_pct": round(busy_ms / max(span_ms, 1e-6) * 100.0, 2),
        "total_kern_ms": round(total_kern_ms, 3),
        "num_kernels": len(rows),
        "categories": cats,
        "top_kernels": top_k,
    }


def main():
    os.makedirs(PROF_DIR, exist_ok=True)
    for fn in os.listdir(PROF_DIR):
        if fn.startswith("b300_a9_nsys"):
            os.remove(os.path.join(PROF_DIR, fn))

    kill_server()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["SGLANG_CACHE_DIR"] = f"{WORK}/.cache/sglang"
    env["FLASHINFER_WORKSPACE_BASE"] = f"{WORK}/.cache/flashinfer"
    env["TRITON_CACHE_DIR"] = f"{WORK}/.cache/triton"

    rep_base = f"{PROF_DIR}/b300_a9_nsys"
    cmd = [
        "nsys", "profile",
        "-o", rep_base,
        "--force-overwrite=true",
        "-t", "cuda,nvtx,cublas",
        "--cuda-graph-trace=node",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=repeat",
        PYTHON, "-m", "sglang.launch_server",
        "--model-path", MODEL,
        "--served-model-name", SERVED,
        "--host", "127.0.0.1", "--port", str(PORT),
        "--admin-api-key", "sglprof123",
        "--trust-remote-code",
        "--tp-size", "1",
        "--no-ple-offload-embedding",
        "--moe-runner-backend", "flashinfer_cutedsl",
        "--linear-attn-prefill-backend", "flashinfer",
        "--linear-attn-decode-backend", "flashinfer",
        "--mamba-backend", "flashinfer",
        "--mamba-ssm-dtype", "bfloat16",
        "--kv-cache-dtype", "bf16",
        "--qsa-indexer-dtype", "fp8_e4m3",
        "--mm-attention-backend", "sdpa",
        "--reasoning-parser", "qwen4",
        "--tool-call-parser", "qwen4",
        "--enable-cache-report",
        "--speculative-algorithm", "DFLASH",
        "--speculative-draft-model-path", DRAFT,
        "--speculative-dflash-block-size", "8",
        "--speculative-draft-kv-cache-dtype", "bf16",
        "--speculative-draft-attention-backend", "triton",
        "--speculative-use-block-verification",
        "--chunked-prefill-size", "8192",
        "--mem-fraction-static", "0.85",
        "--cuda-graph-max-bs-decode", "128",
        "--max-running-requests", "128",
    ]
    log_path = f"{WORK}/logs/srv_nsys_a9.log"
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)

    try:
        wait_health(proc, timeout_s=360)
        # Warmup
        asyncio.run(fire_batch(1, max_tokens=32, salt="warm1"))
        asyncio.run(fire_batch(8, max_tokens=32, salt="warm8"))

        # 4 captures
        asyncio.run(capture_conc_decode("C1_decode", 1, num_steps=20, wait_before_s=0.12))
        asyncio.run(capture_conc_decode("C32_decode", 32, num_steps=15, wait_before_s=0.35))
        asyncio.run(capture_conc_decode("C128_decode", 128, num_steps=12, wait_before_s=0.55))
        capture_cold_prefill("Prefill_15k", num_steps=4)
    finally:
        # Clean SIGTERM so nsys flushes all .nsys-rep files cleanly!
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=30)
            except Exception:
                pass
        kill_server(proc)

    # Find generated .nsys-rep files
    reps = sorted(
        os.path.join(PROF_DIR, fn)
        for fn in os.listdir(PROF_DIR)
        if fn.startswith("b300_a9_nsys") and fn.endswith(".nsys-rep")
    )
    print(f"\nFound {len(reps)} nsys reports: {reps}", flush=True)
    labels = ["C1_decode", "C32_decode", "C128_decode", "Prefill_15k"]
    out = {}
    for idx, rp in enumerate(reps):
        lbl = labels[idx] if idx < len(labels) else f"trace_{idx+1}"
        print(f"Analyzing {lbl} ({rp})...", flush=True)
        out[lbl] = analyze_sqlite(rp, lbl)
        print(f"  span={out[lbl].get('span_ms')}ms busy={out[lbl].get('busy_pct')}% kernels={out[lbl].get('num_kernels')}", flush=True)
        for c in out[lbl].get("categories", [])[:6]:
            print(f"    {c['category']:28s}: {c['ms']:8.2f} ms ({c['pct']:5.1f}%)", flush=True)

    out_path = f"{WORK}/results/nsys_b300_a9_analysis.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSAVED {out_path}", flush=True)


if __name__ == "__main__":
    main()
