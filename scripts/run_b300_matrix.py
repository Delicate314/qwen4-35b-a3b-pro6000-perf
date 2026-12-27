#!/usr/bin/env python3
"""
Automated Server Lifecycle + Controlled Ablation Runner for Qwen4-35B-A3B on NVIDIA B300 (SM103).
Runs each configuration on CUDA_VISIBLE_DEVICES=0 (port 18000), waits for /health, executes
bench_b300_suite.py, records startup/memory/accept-length metrics, and cleanly stops the server.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

WORK = "/root/xxsyang/qwen4_b300_perf"
PYTHON = f"{WORK}/venv_sglang/bin/python"
BENCH = f"{WORK}/bench_b300_suite.py"
NVFP4_MODEL = f"{WORK}/models/qwen4-35b-a3b-nvfp4"
FP8_MODEL = f"{WORK}/models/qwen4-35b-a3b-fp8-abliterated"
DFLASH_MODEL = f"{WORK}/models/qwen4-35b-a3b-dflash2-incoai"
PORT = 18000
BASE_URL = f"http://127.0.0.1:{PORT}"

COMMON_BASE = [
    "--served-model-name", "qwen4-35b-a3b-fp8-abliterated",
    "--host", "127.0.0.1",
    "--port", str(PORT),
    "--trust-remote-code",
    "--tp-size", "1",
    "--kv-cache-dtype", "bf16",
    "--mm-attention-backend", "sdpa",
    "--reasoning-parser", "qwen4",
    "--tool-call-parser", "qwen4",
    "--enable-cache-report",
    "--chunked-prefill-size", "8192",
    "--mem-fraction-static", "0.85",
]

DFLASH_FLAGS = [
    "--speculative-algorithm", "DFLASH",
    "--speculative-draft-model-path", DFLASH_MODEL,
    "--speculative-dflash-block-size", "8",
    "--speculative-draft-kv-cache-dtype", "bf16",
    "--speculative-draft-attention-backend", "triton",
    "--speculative-use-block-verification",
]

FIGDN_FLAGS = [
    "--linear-attn-prefill-backend", "flashinfer",
    "--linear-attn-decode-backend", "flashinfer",
    "--mamba-backend", "flashinfer",
    "--mamba-ssm-dtype", "bfloat16",
    "--qsa-indexer-dtype", "fp8_e4m3",
]

EXPERIMENTS = {
    # ---------------- TRACK A: NVFP4 Ablation & SM103 MoE Shootout ----------------
    "A0_nvfp4_ar_cpuple_tritongdn": {
        "model": NVFP4_MODEL,
        "flags": [
            "--ple-offload-embedding",
            "--mamba-ssm-dtype", "float32",
            "--cuda-graph-max-bs-decode", "32",
        ],
        "concurrencies": "1,8,32",
    },
    "A1_nvfp4_dflash2_cpuple_tritongdn": {
        "model": NVFP4_MODEL,
        "flags": [
            "--ple-offload-embedding",
            "--mamba-ssm-dtype", "float32",
            "--cuda-graph-max-bs-decode", "32",
        ] + DFLASH_FLAGS,
        "concurrencies": "1,8,32",
    },
    "A2_nvfp4_dflash2_gpuple_tritongdn": {
        "model": NVFP4_MODEL,
        "flags": [
            "--no-ple-offload-embedding",
            "--mamba-ssm-dtype", "float32",
            "--cuda-graph-max-bs-decode", "32",
        ] + DFLASH_FLAGS,
        "concurrencies": "1,8,32",
    },
    "A3_nvfp4_pro6000_champ_marlin": {
        "model": NVFP4_MODEL,
        "flags": [
            "--no-ple-offload-embedding",
            "--moe-runner-backend", "marlin",
            "--cuda-graph-max-bs-decode", "32",
        ] + FIGDN_FLAGS + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64",
    },
    "A4_nvfp4_b300_trtllm": {
        "model": NVFP4_MODEL,
        "flags": [
            "--no-ple-offload-embedding",
            "--moe-runner-backend", "flashinfer_trtllm",
            "--cuda-graph-max-bs-decode", "32",
        ] + FIGDN_FLAGS + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64",
    },
    "A5_nvfp4_b300_cutlass": {
        "model": NVFP4_MODEL,
        "flags": [
            "--no-ple-offload-embedding",
            "--moe-runner-backend", "flashinfer_cutlass",
            "--cuda-graph-max-bs-decode", "32",
        ] + FIGDN_FLAGS + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64",
    },
    "A6_nvfp4_b300_cutedsl": {
        "model": NVFP4_MODEL,
        "flags": [
            "--no-ple-offload-embedding",
            "--moe-runner-backend", "flashinfer_cutedsl",
            "--cuda-graph-max-bs-decode", "32",
        ] + FIGDN_FLAGS + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64",
    },
    "A7_nvfp4_b300_auto_cg128": {
        "model": NVFP4_MODEL,
        "flags": [
            "--no-ple-offload-embedding",
            "--cuda-graph-max-bs-decode", "128",
        ] + FIGDN_FLAGS + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64,96,128",
    },
    "A8_nvfp4_b300_trtllm_mr128": {
        "model": NVFP4_MODEL,
        "flags": [
            "--no-ple-offload-embedding",
            "--moe-runner-backend", "flashinfer_trtllm",
            "--cuda-graph-max-bs-decode", "128",
            "--max-running-requests", "128",
        ] + FIGDN_FLAGS + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64,96,128",
    },
    "A9_nvfp4_b300_cutedsl_mr128": {
        "model": NVFP4_MODEL,
        "flags": [
            "--no-ple-offload-embedding",
            "--moe-runner-backend", "flashinfer_cutedsl",
            "--cuda-graph-max-bs-decode", "128",
            "--max-running-requests", "128",
        ] + FIGDN_FLAGS + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64,96,128",
    },

    # ---------------- TRACK B: Strictly Lossless FP8 on B300 ----------------
    "B0_fp8_ar_cpuple_triton": {
        "model": FP8_MODEL,
        "flags": [
            "--ple-offload-embedding",
            "--mamba-ssm-dtype", "float32",
            "--moe-runner-backend", "triton",
            "--fp8-gemm-backend", "cutlass",
            "--cuda-graph-max-bs-decode", "32",
        ],
        "concurrencies": "1,8,32",
    },
    "B1_fp8_pro6000_sgl12_cpuple": {
        "model": FP8_MODEL,
        "flags": [
            "--ple-offload-embedding",
            "--mamba-ssm-dtype", "float32",
            "--moe-runner-backend", "triton",
            "--fp8-gemm-backend", "cutlass",
            "--mamba-backend", "flashinfer",
            "--cuda-graph-max-bs-decode", "32",
        ] + DFLASH_FLAGS,
        "concurrencies": "1,8,32",
    },
    "B2_fp8_b300_gpuple_figdn_triton": {
        "model": FP8_MODEL,
        "flags": [
            "--no-ple-offload-embedding",
            "--moe-runner-backend", "triton",
            "--fp8-gemm-backend", "cutlass",
            "--cuda-graph-max-bs-decode", "128",
            "--max-running-requests", "128",
        ] + FIGDN_FLAGS + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64,96,128",
    },
    "B3_fp8_b300_gpuple_figdn_deepgemm": {
        "model": FP8_MODEL,
        "flags": [
            "--no-ple-offload-embedding",
            "--moe-runner-backend", "deep_gemm",
            "--fp8-gemm-backend", "deep_gemm",
            "--cuda-graph-max-bs-decode", "128",
            "--max-running-requests", "128",
        ] + FIGDN_FLAGS + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64,96,128",
    },
    "B5_fp8_b300_gpuple_figdn_auto": {
        "model": FP8_MODEL,
        "flags": [
            "--no-ple-offload-embedding",
            "--cuda-graph-max-bs-decode", "128",
            "--max-running-requests", "128",
        ] + FIGDN_FLAGS + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64,96,128",
    },
}


def kill_server(proc=None):
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
    # Ensure no lingering sglang child on our port
    subprocess.run(
        f"pkill -9 -f 'sglang\\.launch_server.*--port {PORT}' 2>/dev/null || true",
        shell=True,
    )
    subprocess.run(
        f"pkill -9 -f 'sglang::scheduler' 2>/dev/null || true",
        shell=True,
    )
    time.sleep(2)


def wait_health(proc, log_path: str, timeout_s: int = 420) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            print(f"  [ERROR] Server exited early rc={proc.returncode}", flush=True)
            return False
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                if r.status == 200:
                    print(f"  [OK] Server ready in {time.time() - t0:.1f}s", flush=True)
                    return True
        except Exception:
            pass
        time.sleep(2)
    print(f"  [ERROR] Server timed out after {timeout_s}s", flush=True)
    return False


def run_one_exp(name: str, cfg: dict):
    out_json = f"{WORK}/results/{name}.json"
    log_path = f"{WORK}/logs/srv_{name}.log"
    print(f"\n============================================================", flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] EXP: {name}", flush=True)
    print(f"============================================================", flush=True)

    kill_server()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["SGLANG_CACHE_DIR"] = f"{WORK}/.cache/sglang"
    env["FLASHINFER_WORKSPACE_BASE"] = f"{WORK}/.cache/flashinfer"
    env["TRITON_CACHE_DIR"] = f"{WORK}/.cache/triton"
    os.makedirs(env["SGLANG_CACHE_DIR"], exist_ok=True)
    os.makedirs(env["FLASHINFER_WORKSPACE_BASE"], exist_ok=True)
    os.makedirs(env["TRITON_CACHE_DIR"], exist_ok=True)

    cmd = [PYTHON, "-m", "sglang.launch_server", "--model-path", cfg["model"]] + COMMON_BASE + cfg["flags"]
    print("  CMD:", " ".join(cmd), flush=True)

    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)

    try:
        if not wait_health(proc, log_path, timeout_s=900):
            tail = open(log_path, errors="replace").read()[-1500:]
            with open(out_json, "w") as f:
                json.dump({"tag": name, "status": "STARTUP_FAILED", "log_tail": tail}, f, indent=2)
            print("  LOG TAIL:\n" + tail[-800:], flush=True)
            return

        bench_cmd = [
            PYTHON, BENCH,
            "--tag", name,
            "--base-url", BASE_URL,
            "--out", out_json,
            "--server-log", log_path,
            "--concurrencies", cfg["concurrencies"],
        ]
        p = subprocess.run(bench_cmd, text=True)
        if p.returncode != 0:
            print(f"  [WARN] bench exited rc={p.returncode}", flush=True)
            tail = open(log_path, errors="replace").read()[-1200:]
            print("  SERVER LOG TAIL:\n" + tail[-800:], flush=True)
    finally:
        kill_server(proc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", help="Experiment names to run")
    args = ap.parse_args()
    for name in args.names:
        if name not in EXPERIMENTS:
            print(f"Unknown exp: {name}", file=sys.stderr)
            sys.exit(1)
        run_one_exp(name, EXPERIMENTS[name])


if __name__ == "__main__":
    main()
