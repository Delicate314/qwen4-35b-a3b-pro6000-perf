#!/usr/bin/env python3
"""
SGLang + DFlash2 Strictly Lossless Shootout (Batch B):
Focus on eliminating the 1.54 ms/step GPU idle bubble found by nsys + comparing
Triton draft attention, compact 2048 draft window, BF16 vs FP8 KV, and SGLang native MTP.
"""
import json
import os
import re
import subprocess
import time
import urllib.request

SGLANG_PY = "/content/venv_sglang/bin/python"
MODEL = "/content/models/qwen4-35b-a3b-fp8-abliterated"
DRAFT_INCOAI = "/content/models/qwen4-35b-a3b-dflash2-incoai"

COMMON_BASE = [
    "--model-path", MODEL,
    "--served-model-name", "qwen4-35b-a3b-fp8-abliterated",
    "--host", "0.0.0.0", "--port", "8000",
    "--trust-remote-code",
    "--tp-size", "1",
    "--ple-offload-embedding",
    "--mamba-ssm-dtype", "float32",
    "--mm-attention-backend", "sdpa",
    "--reasoning-parser", "qwen4",
    "--tool-call-parser", "qwen4",
    "--moe-runner-backend", "triton",
    "--fp8-gemm-backend", "cutlass",
    "--cuda-graph-max-bs-decode", "32",
]

EXPERIMENTS = [
    {
        "tag": "sgl07_dflash2_triton_draft_attn_bf16kv",
        "desc": "DFlash2 (incoai) + Triton draft attn (no FlashInfer plan bubble) + FlashInfer Mamba + BF16 KV + FP32 SSM",
        "extra_args": [
            "--kv-cache-dtype", "bf16",
            "--mem-fraction-static", "0.85",
            "--mamba-backend", "flashinfer",
            "--speculative-algorithm", "DFLASH",
            "--speculative-draft-model-path", DRAFT_INCOAI,
            "--speculative-dflash-block-size", "8",
            "--speculative-draft-kv-cache-dtype", "bf16",
            "--speculative-draft-attention-backend", "triton",
            "--speculative-use-block-verification",
            "--disable-prefill-cuda-graph",
        ],
    },
    {
        "tag": "sgl08_dflash2_triton_draft_win2048_bf16kv",
        "desc": "DFlash2 (incoai) + Triton draft attn + compact window 2048 + mem 0.90 + BF16 KV + FP32 SSM",
        "extra_args": [
            "--kv-cache-dtype", "bf16",
            "--mem-fraction-static", "0.90",
            "--mamba-backend", "flashinfer",
            "--speculative-algorithm", "DFLASH",
            "--speculative-draft-model-path", DRAFT_INCOAI,
            "--speculative-dflash-block-size", "8",
            "--speculative-draft-kv-cache-dtype", "bf16",
            "--speculative-draft-attention-backend", "triton",
            "--speculative-draft-window-size", "2048",
            "--speculative-use-block-verification",
            "--disable-prefill-cuda-graph",
        ],
    },
    {
        "tag": "sgl09_dflash2_triton_draft_fa3_check",
        "desc": "DFlash2 (incoai) + FA3 draft attn check + FlashInfer Mamba + BF16 KV + FP32 SSM",
        "extra_args": [
            "--kv-cache-dtype", "bf16",
            "--mem-fraction-static", "0.85",
            "--mamba-backend", "flashinfer",
            "--speculative-algorithm", "DFLASH",
            "--speculative-draft-model-path", DRAFT_INCOAI,
            "--speculative-dflash-block-size", "8",
            "--speculative-draft-kv-cache-dtype", "bf16",
            "--speculative-draft-attention-backend", "fa3",
            "--speculative-use-block-verification",
            "--disable-prefill-cuda-graph",
        ],
    },
    {
        "tag": "sgl10_dflash2_triton_draft_nvfp4kv",
        "desc": "DFlash2 (incoai) + Triton draft attn + NVFP4 KV (original Qwen4 default) + FP32 SSM",
        "extra_args": [
            "--kv-cache-dtype", "nvfp4",
            "--mem-fraction-static", "0.88",
            "--mamba-backend", "flashinfer",
            "--speculative-algorithm", "DFLASH",
            "--speculative-draft-model-path", DRAFT_INCOAI,
            "--speculative-dflash-block-size", "8",
            "--speculative-draft-kv-cache-dtype", "bf16",
            "--speculative-draft-attention-backend", "triton",
            "--speculative-draft-window-size", "2048",
            "--speculative-use-block-verification",
            "--disable-prefill-cuda-graph",
        ],
    },
    {
        "tag": "sgl11_sglang_native_mtp_k3_bf16kv",
        "desc": "SGLang Native Qwen4 MTP (NEXTN k=3) + SM120-Triton MoE + BF16 KV + FP32 SSM",
        "extra_args": [
            "--kv-cache-dtype", "bf16",
            "--mem-fraction-static", "0.88",
            "--mamba-backend", "flashinfer",
            "--speculative-algorithm", "NEXTN",
            "--speculative-num-steps", "3",
            "--speculative-eagle-topk", "1",
            "--speculative-num-draft-tokens", "4",
            "--disable-prefill-cuda-graph",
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


def wait_health(proc, timeout_s=240):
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
    steps, peaks, als = [], [], []
    kv_lines = []
    with open(log_path) as f:
        for line in f:
            if "KV Cache is allocated" in line or "DFLASH draft runner" in line:
                kv_lines.append(line.strip())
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
        "kv_lines": kv_lines[:4],
    }


def main():
    os.makedirs("/content/results/sglang_logs", exist_ok=True)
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

        ok, boot_s, msg = wait_health(proc, timeout_s=240)
        print(f"Startup: ok={ok}, boot={boot_s}s, msg={msg}", flush=True)
        if not ok:
            logf.close()
            with open(log_path) as f:
                tail = "".join(f.readlines()[-30:])
            print("STARTUP FAILED TAIL:\n" + tail, flush=True)
            with open(out_json, "w") as f:
                json.dump({"tag": tag, "status": "STARTUP_FAILED", "boot_s": boot_s, "msg": msg, "log_tail": tail}, f, indent=2)
            kill_servers()
            continue

        bp = subprocess.run([
            SGLANG_PY, "-u", "/content/bench_sglang_dflash2.py",
            "--tag", tag,
            "--output", out_json,
            "--concurrencies", "1,4,16",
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

    kill_servers()
    print("\n=== BATCH_SGLANG_B_DONE ===", flush=True)


if __name__ == "__main__":
    main()
