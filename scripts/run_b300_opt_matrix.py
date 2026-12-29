#!/usr/bin/env python3
"""
Controlled B300 (SM103) MFU & MBU Optimization Ablation Runner.
Runs strictly isolated on CUDA_VISIBLE_DEVICES=2 (port 18002) using safe
process-group teardown (never touches other users' GPUs or processes).
Compares O1..O6 directly against the A9 baseline using identical bench_b300_suite.py.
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
DFLASH_MODEL = f"{WORK}/models/qwen4-35b-a3b-dflash2-incoai"
PORT = int(os.environ.get("PORT", "18002"))
GPU_ID = os.environ.get("GPU_ID", "2")
BASE_URL = f"http://127.0.0.1:{PORT}"

COMMON_OPT_BASE = [
    "--served-model-name", "qwen4-35b-a3b-fp8-abliterated",
    "--host", "127.0.0.1",
    "--port", str(PORT),
    "--trust-remote-code",
    "--tp-size", "1",
    "--mm-attention-backend", "sdpa",
    "--reasoning-parser", "qwen4",
    "--tool-call-parser", "qwen4",
    "--enable-cache-report",
    "--chunked-prefill-size", "16384",
    "--max-prefill-tokens", "32768",
    "--mem-fraction-static", "0.85",
    "--no-ple-offload-embedding",
    "--moe-runner-backend", "flashinfer_cutedsl",
    "--qsa-indexer-dtype", "fp8_e4m3",
]

DFLASH_FLAGS = [
    "--speculative-algorithm", "DFLASH",
    "--speculative-draft-model-path", DFLASH_MODEL,
    "--speculative-dflash-block-size", "8",
    "--speculative-draft-kv-cache-dtype", "bf16",
    "--speculative-draft-attention-backend", "triton",
    "--speculative-use-block-verification",
]

FIGDN_FULL = [
    "--linear-attn-prefill-backend", "flashinfer",
    "--linear-attn-decode-backend", "flashinfer",
    "--mamba-backend", "flashinfer",
    "--mamba-ssm-dtype", "bfloat16",
]

FIGDN_TRITON_VERIFY = [
    "--linear-attn-prefill-backend", "flashinfer",
    "--linear-attn-decode-backend", "flashinfer",
    "--linear-attn-verify-backend", "triton",
    "--mamba-backend", "flashinfer",
    "--mamba-ssm-dtype", "bfloat16",
]

EXPERIMENTS = {
    # O1: A9 + QSA TMA Bitmask Prefill + _compact_kv early-exit + chunk=16384 (strict BF16 KV)
    "O1_qsa_tma_chunk16k_bf16kv": {
        "model": NVFP4_MODEL,
        "flags": [
            "--kv-cache-dtype", "bf16",
            "--cuda-graph-max-bs-decode", "128",
            "--max-running-requests", "128",
        ] + FIGDN_FULL + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64,96,128",
    },
    # O2: O1 + --linear-attn-verify-backend triton (lossless (u,k,g) tuple verify, eliminates 9x GDN state writes!)
    "O2_gdn_verify_triton_bf16kv": {
        "model": NVFP4_MODEL,
        "flags": [
            "--kv-cache-dtype", "bf16",
            "--cuda-graph-max-bs-decode", "128",
            "--max-running-requests", "128",
        ] + FIGDN_TRITON_VERIFY + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64,96,128",
    },
    # O3: O1 + ReplaySSM speculative ring (compare vs O2 lossless tuple verify)
    "O3_gdn_replayssm_spec_bf16kv": {
        "model": NVFP4_MODEL,
        "flags": [
            "--kv-cache-dtype", "bf16",
            "--enable-linear-replayssm-spec",
            "--cuda-graph-max-bs-decode", "128",
            "--max-running-requests", "128",
        ] + FIGDN_TRITON_VERIFY + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64,96,128",
    },
    # O3b: Scale O3 ReplaySSM champion to CG=256 / MR=256 with mem-fraction-static=0.78
    "O3b_replayssm_bf16kv_mr256": {
        "model": NVFP4_MODEL,
        "flags": [
            "--kv-cache-dtype", "bf16",
            "--enable-linear-replayssm-spec",
            "--cuda-graph-max-bs-decode", "256",
            "--max-running-requests", "256",
            "--mem-fraction-static", "0.78",
        ] + FIGDN_TRITON_VERIFY + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64,96,128,192,256",
    },
    # O2b: Scale O2 lossless-tuple-verify to CG=256 / MR=256 with mem-fraction-static=0.78
    "O2b_gdn_triton_bf16kv_mr256": {
        "model": NVFP4_MODEL,
        "flags": [
            "--kv-cache-dtype", "bf16",
            "--cuda-graph-max-bs-decode", "256",
            "--max-running-requests", "256",
            "--mem-fraction-static", "0.78",
        ] + FIGDN_TRITON_VERIFY + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64,96,128,192,256",
    },
    # O4: O1 + Native Blackwell FP4 KV cache (fp4_e4m3_block16) + _gather_fp4_kv_paged early-exit
    "O4_fp4kv_gdn_fi": {
        "model": NVFP4_MODEL,
        "flags": [
            "--kv-cache-dtype", "fp4_e4m3_block16",
            "--cuda-graph-max-bs-decode", "128",
            "--max-running-requests", "128",
        ] + FIGDN_FULL + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64,96,128",
    },
    # O5: Combine ALL wins: QSA TMA Prefill + chunk=16K + GDN Triton verify + FP4 KV early-exit
    "O5_fp4kv_gdn_triton_verify": {
        "model": NVFP4_MODEL,
        "flags": [
            "--kv-cache-dtype", "fp4_e4m3_block16",
            "--cuda-graph-max-bs-decode", "128",
            "--max-running-requests", "128",
        ] + FIGDN_TRITON_VERIFY + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64,96,128",
    },
    # O6: Scale O5 to CG=256 / MR=256 (C=1..256)
    "O6_fp4kv_gdn_triton_mr256": {
        "model": NVFP4_MODEL,
        "flags": [
            "--kv-cache-dtype", "fp4_e4m3_block16",
            "--cuda-graph-max-bs-decode", "256",
            "--max-running-requests", "256",
        ] + FIGDN_TRITON_VERIFY + DFLASH_FLAGS,
        "concurrencies": "1,32,64,128,192,256",
    },
    # O7_fi_megamoe: End-to-end SGLang FlashInfer MegaMoE (world_size=1, in-kernel FC2 reduce + decode workspace)
    "O7_flashinfer_megamoe_bf16kv": {
        "model": NVFP4_MODEL,
        "env": {
            "SGLANG_FLASHINFER_MEGAMOE_IN_KERNEL_FC2_REDUCE": "1",
            "SGLANG_FLASHINFER_MEGAMOE_DECODE_MAX_TOKENS_PER_RANK": "2048",
        },
        "override_moe_backend": "flashinfer_megamoe",
        "flags": [
            "--moe-a2a-backend", "flashinfer_megamoe",
            "--speculative-moe-runner-backend", "flashinfer_cutedsl",
            "--disable-flashinfer-autotune",
            "--kv-cache-dtype", "bf16",
            "--enable-linear-replayssm-spec",
            "--cuda-graph-max-bs-decode", "128",
            "--max-running-requests", "128",
            "--mem-fraction-static", "0.78",
        ] + FIGDN_TRITON_VERIFY + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64,96,128",
    },
    # O8_hybrid_fused_moe: Single-GPU B300 Hybrid Dual-Path Fused NVFP4 MoE (swap_ab<=1024, FusedAct+FusedFin>=2048) + AutoTuner!
    "O8_hybrid_fused_moe_mr256": {
        "model": NVFP4_MODEL,
        "env": {
            "SGLANG_B300_HYBRID_NOSWAP_MOE": "1",
            "SGLANG_FLASHINFER_AUTOTUNE_EXTEND": "1",
        },
        "flags": [
            "--kv-cache-dtype", "bf16",
            "--enable-linear-replayssm-spec",
            "--cuda-graph-max-bs-decode", "256",
            "--max-running-requests", "256",
            "--mem-fraction-static", "0.76",
        ] + FIGDN_TRITON_VERIFY + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64,96,128,192,256",
    },
    # O8b: O8 with mem-fraction-static=0.68 so 16384-token extend autotune completes cleanly (~2.74M KV tokens still free!)
    "O8b_hybrid_fused_moe_mr256_mem68": {
        "model": NVFP4_MODEL,
        "env": {
            "SGLANG_B300_HYBRID_NOSWAP_MOE": "1",
            "SGLANG_FLASHINFER_AUTOTUNE_EXTEND": "1",
        },
        "flags": [
            "--kv-cache-dtype", "bf16",
            "--enable-linear-replayssm-spec",
            "--cuda-graph-max-bs-decode", "256",
            "--max-running-requests", "256",
            "--mem-fraction-static", "0.68",
        ] + FIGDN_TRITON_VERIFY + DFLASH_FLAGS,
        "concurrencies": "1,8,16,32,64,96,128,192,256",
    },
}


def kill_server(proc=None):
    if proc is not None:
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
    # Only clean up any orphaned server bound specifically to our unique PORT
    subprocess.run(
        f"pkill -9 -f 'sglang\\.launch_server.*--port {PORT}' 2>/dev/null || true",
        shell=True,
    )
    time.sleep(3)


def wait_health(proc, log_path: str, timeout_s: int = 600) -> bool:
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
    print(f"[{time.strftime('%H:%M:%S')}] EXP: {name} (GPU {GPU_ID}, port {PORT})", flush=True)
    print(f"============================================================", flush=True)

    kill_server()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = GPU_ID
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["SGLANG_CACHE_DIR"] = f"{WORK}/.cache/sglang"
    env["FLASHINFER_WORKSPACE_BASE"] = f"{WORK}/.cache/flashinfer"
    env["TRITON_CACHE_DIR"] = f"{WORK}/.cache/triton"
    for k, v in cfg.get("env", {}).items():
        env[k] = str(v)

    base_flags = list(COMMON_OPT_BASE)
    if "override_moe_backend" in cfg:
        idx = base_flags.index("--moe-runner-backend")
        base_flags[idx + 1] = cfg["override_moe_backend"]
    cmd = [PYTHON, "-m", "sglang.launch_server", "--model-path", cfg["model"]] + base_flags + cfg["flags"]
    print("  CMD:", " ".join(cmd), flush=True)

    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)

    try:
        if not wait_health(proc, log_path, timeout_s=600):
            tail = open(log_path, errors="replace").read()[-2000:]
            with open(out_json, "w") as f:
                json.dump({"tag": name, "status": "STARTUP_FAILED", "log_tail": tail}, f, indent=2)
            print("  LOG TAIL:\n" + tail[-1000:], flush=True)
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
