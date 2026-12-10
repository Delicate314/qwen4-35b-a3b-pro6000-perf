#!/usr/bin/env python3
"""
SGLang + DFlash2 Strictly Lossless Shootout (Batch A):
- sgl00: No-spec lossless baseline (FP8 target + FP32 GDN SSM + BF16 KV + tuned SM120 Triton MoE)
- sgl02: DFlash2 (incoai) + tuned SM120 Triton MoE + cutlass FP8 GEMM + BF16 KV + FP32 SSM
- sgl03: DFlash2 (incoai) + Humming W8A16 MoE + cutlass FP8 GEMM + BF16 KV + FP32 SSM
- sgl05: DFlash2 (RadixArk) + Humming W8A16 MoE + cutlass FP8 GEMM + BF16 KV + FP32 SSM
- sgl06: DFlash2 (RadixArk) + tuned SM120 Triton MoE + cutlass FP8 GEMM + BF16 KV + FP32 SSM
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

SGLANG_PY = "/content/venv_sglang/bin/python"
MODEL = "/content/models/qwen4-35b-a3b-fp8-abliterated"
DRAFT_INCOAI = "/content/models/qwen4-35b-a3b-dflash2-incoai"
DRAFT_RADIXARK = "/content/models/qwen4-35b-a3b-dflash2-radixark"

COMMON_BASE = [
    "--model-path", MODEL,
    "--served-model-name", "qwen4-35b-a3b-fp8-abliterated",
    "--host", "0.0.0.0", "--port", "8000",
    "--trust-remote-code",
    "--tp-size", "1",
    "--ple-offload-embedding",
    "--mamba-ssm-dtype", "float32",
    "--kv-cache-dtype", "bf16",
    "--mm-attention-backend", "sdpa",
    "--reasoning-parser", "qwen4",
    "--tool-call-parser", "qwen4",
    "--mem-fraction-static", "0.85",
    "--cuda-graph-max-bs-decode", "32",
]

EXPERIMENTS = [
    {
        "tag": "sgl00_nospec_triton_sm120_bf16kv",
        "desc": "Lossless no-spec baseline (FP8 target + FP32 SSM + BF16 KV + SM120-tuned Triton MoE)",
        "extra_args": [
            "--moe-runner-backend", "triton",
            "--fp8-gemm-backend", "cutlass",
        ],
    },
    {
        "tag": "sgl02_dflash2_incoai_triton_sm120_bf16kv",
        "desc": "DFlash2 (incoai) + SM120-tuned Triton MoE + cutlass FP8 GEMM + BF16 KV + FP32 SSM",
        "extra_args": [
            "--moe-runner-backend", "triton",
            "--fp8-gemm-backend", "cutlass",
            "--speculative-algorithm", "DFLASH",
            "--speculative-draft-model-path", DRAFT_INCOAI,
            "--speculative-dflash-block-size", "8",
            "--speculative-draft-kv-cache-dtype", "bf16",
            "--speculative-use-block-verification",
        ],
    },
    {
        "tag": "sgl03_dflash2_incoai_deepgemm_bf16kv",
        "desc": "DFlash2 (incoai) + DeepGEMM MoE + BF16 KV + FP32 SSM",
        "extra_args": [
            "--moe-runner-backend", "deep_gemm",
            "--speculative-algorithm", "DFLASH",
            "--speculative-draft-model-path", DRAFT_INCOAI,
            "--speculative-dflash-block-size", "8",
            "--speculative-draft-kv-cache-dtype", "bf16",
            "--speculative-use-block-verification",
        ],
    },
    {
        "tag": "sgl04_dflash2_incoai_cutlass_bf16kv",
        "desc": "DFlash2 (incoai) + CUTLASS MoE + cutlass FP8 GEMM + BF16 KV + FP32 SSM",
        "extra_args": [
            "--moe-runner-backend", "cutlass",
            "--fp8-gemm-backend", "cutlass",
            "--speculative-algorithm", "DFLASH",
            "--speculative-draft-model-path", DRAFT_INCOAI,
            "--speculative-dflash-block-size", "8",
            "--speculative-draft-kv-cache-dtype", "bf16",
            "--speculative-use-block-verification",
        ],
    },
    {
        "tag": "sgl05_dflash2_incoai_mamba_flashinfer",
        "desc": "DFlash2 (incoai) + SM120-tuned Triton MoE + FlashInfer Mamba/GDN + BF16 KV + FP32 SSM",
        "extra_args": [
            "--moe-runner-backend", "triton",
            "--fp8-gemm-backend", "cutlass",
            "--mamba-backend", "flashinfer",
            "--speculative-algorithm", "DFLASH",
            "--speculative-draft-model-path", DRAFT_INCOAI,
            "--speculative-dflash-block-size", "8",
            "--speculative-draft-kv-cache-dtype", "bf16",
            "--speculative-use-block-verification",
        ],
    },
    {
        "tag": "sgl06_dflash2_radixark_triton_sm120_bf16kv",
        "desc": "DFlash2 (RadixArk base) + SM120-tuned Triton MoE + cutlass FP8 GEMM + BF16 KV + FP32 SSM",
        "extra_args": [
            "--moe-runner-backend", "triton",
            "--fp8-gemm-backend", "cutlass",
            "--speculative-algorithm", "DFLASH",
            "--speculative-draft-model-path", DRAFT_RADIXARK,
            "--speculative-dflash-block-size", "8",
            "--speculative-draft-kv-cache-dtype", "bf16",
            "--speculative-use-block-verification",
        ],
    },
]


def kill_servers():
    subprocess.run("pkill -f 'sglang.launch_server|sglang::|vllm serve' || true", shell=True)
    for _ in range(30):
        mem = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).decode().strip())
        if mem < 1000:
            return
        time.sleep(1)
    subprocess.run("pkill -9 -f 'sglang|vllm' || true", shell=True)
    time.sleep(3)


def wait_health(proc, log_path, timeout_s=360):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            return False, round(time.time() - t0, 1), f"Exited rc={proc.returncode}"
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
                if r.status == 200:
                    return True, round(time.time() - t0, 1), "OK"
        except Exception:
            pass
        time.sleep(2)
    return False, round(time.time() - t0, 1), "TIMEOUT"


def parse_c1_step_ms(log_path):
    """Extract C=1 step time and peak gen throughput from SGLang decode batch logs."""
    steps = []
    peaks = []
    als = []
    kv_line = ""
    moe_warn = False
    with open(log_path) as f:
        for line in f:
            if "KV Cache is allocated" in line and not kv_line:
                kv_line = line.strip()
            if "Using default MoE kernel config" in line:
                moe_warn = True
            if "#running-req: 1," in line and "gen throughput (token/s):" in line:
                m_tps = re.search(r"gen throughput \(token/s\):\s*([0-9.]+)", line)
                m_al = re.search(r"accept len:\s*([0-9.]+)", line)
                if m_tps:
                    tps = float(m_tps.group(1))
                    if tps > 50:
                        peaks.append(tps)
                        al = float(m_al.group(1)) if m_al else 1.0
                        als.append(al)
                        steps.append(al / tps * 1000.0)
    return {
        "c1_step_ms_median": round(sorted(steps)[len(steps)//2], 3) if steps else None,
        "c1_step_ms_min": round(min(steps), 3) if steps else None,
        "c1_log_peak_tps": round(max(peaks), 2) if peaks else None,
        "c1_log_al_max": round(max(als), 3) if als else None,
        "c1_log_al_avg": round(sum(als)/len(als), 3) if als else None,
        "num_c1_samples": len(steps),
        "kv_cache_line": kv_line,
        "default_moe_warning": moe_warn,
    }


def main():
    os.makedirs("/content/results/sglang_logs", exist_ok=True)
    os.makedirs("/content/results/greedy_check", exist_ok=True)

    for exp in EXPERIMENTS:
        tag = exp["tag"]
        out_json = f"/content/results/{tag}.json"
        log_path = f"/content/results/sglang_logs/{tag}.log"
        print(f"\n================ {tag} ================", flush=True)
        print(f"Desc: {exp['desc']}", flush=True)
        kill_servers()

        cmd = [SGLANG_PY, "-m", "sglang.launch_server"] + COMMON_BASE + exp["extra_args"]
        env = os.environ.copy()
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        logf = open(log_path, "w")
        proc = subprocess.Popen(cmd, stdout=logf, stderr=logf, env=env, start_new_session=True)

        ok, boot_s, msg = wait_health(proc, log_path, timeout_s=360)
        print(f"Startup: ok={ok}, boot={boot_s}s, msg={msg}", flush=True)
        if not ok:
            logf.close()
            with open(log_path) as f:
                tail = "".join(f.readlines()[-40:])
            print("STARTUP FAILED TAIL:\n" + tail, flush=True)
            with open(out_json, "w") as f:
                json.dump({"tag": tag, "status": "STARTUP_FAILED", "boot_s": boot_s, "msg": msg, "log_tail": tail}, f, indent=2)
            kill_servers()
            continue

        # Run benchmark
        bp = subprocess.run([
            SGLANG_PY, "-u", "/content/bench_sglang_dflash2.py",
            "--tag", tag,
            "--output", out_json,
            "--concurrencies", "1,4,16",
            "--save-greedy-dir", "/content/results/greedy_check",
            "--log-path", log_path,
        ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(bp.stdout, flush=True)

        logf.flush()
        stats = parse_c1_step_ms(log_path)
        print(f"Log stats: {json.dumps(stats)}", flush=True)

        if os.path.exists(out_json):
            with open(out_json) as f:
                d = json.load(f)
            d["status"] = "OK" if bp.returncode == 0 else f"BENCH_ERR_{bp.returncode}"
            d["boot_s"] = boot_s
            d["desc"] = exp["desc"]
            d["extra_args"] = exp["extra_args"]
            d["log_stats"] = stats
            with open(out_json, "w") as f:
                json.dump(d, f, indent=2)

        logf.close()

    # Compute greedy exact lossless match vs sgl00
    ref_p = "/content/results/greedy_check/sgl00_nospec_triton_sm120_bf16kv_greedy.json"
    if os.path.exists(ref_p):
        print("\n================ GREEDY LOSSLESS DIFF vs sgl00_nospec ================", flush=True)
        with open(ref_p) as f:
            ref = json.load(f)
        for exp in EXPERIMENTS[1:]:
            gp = f"/content/results/greedy_check/{exp['tag']}_greedy.json"
            if not os.path.exists(gp):
                continue
            with open(gp) as f:
                cand = json.load(f)
            print(f"--- {exp['tag']} ---", flush=True)
            for k in ref:
                a, b = ref[k], cand.get(k, "")
                # longest common prefix
                lcp = 0
                for ca, cb in zip(a, b):
                    if ca != cb:
                        break
                    lcp += 1
                print(f"  {k}: exact={a == b}, len_ref={len(a)}, len_cand={len(b)}, common_prefix={lcp}/{min(len(a), len(b))} chars", flush=True)

    kill_servers()
    print("\n=== BATCH_SGLANG_A_DONE ===", flush=True)


if __name__ == "__main__":
    main()
