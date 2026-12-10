#!/usr/bin/env python3
"""
Batch 5 Final Peak Shootout:
  exp10a_triton_fp16ssm_k2_mm       : Ultimate Multimodal Champion Candidate #1 (Triton + FP16 SSM + MTP k=2 + CG320)
  exp10b_humming_fp16ssm_k2_mm      : Ultimate Multimodal Champion Candidate #2 (Humming + FP16 SSM + MTP k=2 + CG320)
  exp10c_triton_fp16ssm_k2_langonly : Pure-Text Ceiling (Triton + FP16 SSM + MTP k=2 + lang-only + CG320, up to C=320)
  exp10d_humming_fp16ssm_k1_langonly: Extreme Concurrency Ceiling (Humming + FP16 SSM + MTP k=1 + lang-only, C=256/384/448)
"""
import json
import os
import subprocess

COMMON_BASE = [
    "--enable-prefix-caching",
    "--max-model-len", "auto",
    "--disable-flashinfer-autotune",
    "--kv-cache-dtype", "nvfp4",
    "--attention-config.indexer_kv_dtype", "fp8",
    "--enable-auto-tool-choice",
    "--tool-call-parser", "qwen4",
    "--reasoning-parser", "qwen4",
]

MM_FLAG = ["--mm-encoder-attn-backend", "TORCH_SDPA"]
LANG_ONLY = ["--language-model-only"]
SCHED_CG320 = [
    "--gpu-memory-utilization", "0.96",
    "--max-num-batched-tokens", "16384",
    "--max-num-seqs", "512",
    "--compilation-config", '{"cudagraph_mode":"FULL_AND_PIECEWISE","max_decode_cudagraph_capture_requests":320}',
]
MTP_K2 = ["--speculative-config", '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}']
MTP_K1 = ["--speculative-config", '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}']

EXPERIMENTS = [
    ("exp10a_triton_fp16ssm_k2_mm", {
        "desc": "Multimodal Champion #1: Triton MoE + FP16 GDN SSM + MTP k=2 + Sched/CG320",
        "vllm_args": COMMON_BASE + MM_FLAG + MTP_K2 + ["--moe-backend", "triton", "--mamba-ssm-cache-dtype", "float16"] + SCHED_CG320,
        "env": {},
        "concurrencies": "8,32,64,96,128,256,304",
        "skip_temp1": False,
        "quality": True,
    }),
    ("exp10b_humming_fp16ssm_k2_mm", {
        "desc": "Multimodal Champion #2: Humming W8A16 MoE + FP16 GDN SSM + MTP k=2 + Sched/CG320",
        "vllm_args": COMMON_BASE + MM_FLAG + MTP_K2 + ["--moe-backend", "humming", "--mamba-ssm-cache-dtype", "float16"] + SCHED_CG320,
        "env": {},
        "concurrencies": "8,32,64,96,128,256,304",
        "skip_temp1": False,
        "quality": True,
    }),
    ("exp10c_triton_fp16ssm_k2_langonly", {
        "desc": "Pure-Text Ceiling: Triton MoE + FP16 GDN SSM + MTP k=2 + lang-only + Sched/CG320",
        "vllm_args": COMMON_BASE + LANG_ONLY + MTP_K2 + ["--moe-backend", "triton", "--mamba-ssm-cache-dtype", "float16"] + SCHED_CG320,
        "env": {},
        "concurrencies": "32,64,96,128,256,320",
        "skip_temp1": False,
        "quality": False,
    }),
    ("exp10d_humming_fp16ssm_k1_langonly", {
        "desc": "Extreme Concurrency Ceiling: Humming W8A16 + FP16 GDN SSM + MTP k=1 + lang-only + CG320",
        "vllm_args": COMMON_BASE + LANG_ONLY + MTP_K1 + ["--moe-backend", "humming", "--mamba-ssm-cache-dtype", "float16"] + SCHED_CG320,
        "env": {},
        "concurrencies": "64,128,256,384,448",
        "skip_temp1": True,
        "quality": False,
    }),
]

os.makedirs("/content/exp_configs", exist_ok=True)

for tag, cfg in EXPERIMENTS:
    cfg_path = f"/content/exp_configs/{tag}.json"
    with open(cfg_path, "w") as f:
        json.dump({"desc": cfg["desc"], "vllm_args": cfg["vllm_args"], "env": cfg["env"]}, f, indent=2)
    print(f"\n============================================================", flush=True)
    print(f"RUNNING {tag}: {cfg['desc']}", flush=True)
    print(f"============================================================", flush=True)
    cmd = [
        "python3", "/content/run_exp.py",
        "--tag", tag,
        "--args-file", cfg_path,
        "--concurrencies", cfg["concurrencies"],
        "--prefill-lens", "128,2048,8192",
        "--startup-timeout", "420",
    ]
    if cfg["skip_temp1"]:
        cmd.append("--skip-temp1")
    if cfg["quality"]:
        cmd += ["--quality-out", f"/content/results/{tag}_quality.json"]
    res = subprocess.run(cmd)
    print(f"[{tag}] exit_code={res.returncode}", flush=True)
