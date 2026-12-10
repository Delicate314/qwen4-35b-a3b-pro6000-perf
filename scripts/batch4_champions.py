#!/usr/bin/env python3
"""
Batch 4: Scheduler/CG ablation (fixed) + Extreme Champion Combinations + Quality Verification!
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
SCHED_CG = [
    "--gpu-memory-utilization", "0.96",
    "--max-num-batched-tokens", "16384",
    "--max-num-seqs", "512",
    "--compilation-config", '{"cudagraph_mode":"FULL_AND_PIECEWISE","max_decode_cudagraph_capture_requests":256}',
]
MTP_K3 = ["--speculative-config", '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}']
MTP_K2 = ["--speculative-config", '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}']

EXPERIMENTS = [
    ("exp07a_sched_cg_fixed", {
        "desc": "Single-var ablation: gpu-mem=0.96, batched=16384, seqs=512, decode_cg_reqs=256",
        "vllm_args": COMMON_BASE + MM_FLAG + MTP_K3 + SCHED_CG,
        "env": {},
        "concurrencies": "32,64,96,128,256",
        "skip_temp1": True,
        "quality": False,
    }),
    ("exp08a_lossless_triton_k3", {
        "desc": "Strict FP32-SSM + Triton MoE + MTP k=3 + Sched/CG (Multimodal-compatible)",
        "vllm_args": COMMON_BASE + MM_FLAG + MTP_K3 + ["--moe-backend", "triton"] + SCHED_CG,
        "env": {},
        "concurrencies": "8,32,64,96,128,256",
        "skip_temp1": False,
        "quality": True,
    }),
    ("exp09a_ultra_triton_fp16ssm_k3", {
        "desc": "Champion #1: Triton MoE + FP16 GDN SSM + MTP k=3 + Sched/CG (Multimodal-compatible)",
        "vllm_args": COMMON_BASE + MM_FLAG + MTP_K3 + ["--moe-backend", "triton", "--mamba-ssm-cache-dtype", "float16"] + SCHED_CG,
        "env": {},
        "concurrencies": "8,32,64,96,128,256,384",
        "skip_temp1": False,
        "quality": True,
    }),
    ("exp09b_ultra_humming_fp16ssm_k3", {
        "desc": "Champion #2: Humming W8A16 MoE + FP16 GDN SSM + MTP k=3 + Sched/CG (Multimodal-compatible)",
        "vllm_args": COMMON_BASE + MM_FLAG + MTP_K3 + ["--moe-backend", "humming", "--mamba-ssm-cache-dtype", "float16"] + SCHED_CG,
        "env": {},
        "concurrencies": "8,32,64,96,128,256,384",
        "skip_temp1": False,
        "quality": True,
    }),
    ("exp09c_ultra_humming_fp16ssm_k3_langonly", {
        "desc": "Pure-Text Ceiling #1: Humming W8A16 + FP16 GDN SSM + MTP k=3 + lang-only + Sched/CG",
        "vllm_args": COMMON_BASE + LANG_ONLY + MTP_K3 + ["--moe-backend", "humming", "--mamba-ssm-cache-dtype", "float16"] + SCHED_CG,
        "env": {},
        "concurrencies": "8,32,64,96,128,256,384",
        "skip_temp1": False,
        "quality": True,
    }),
    ("exp09d_ultra_triton_fp16ssm_k3_langonly", {
        "desc": "Pure-Text Ceiling #2: Triton MoE + FP16 GDN SSM + MTP k=3 + lang-only + Sched/CG",
        "vllm_args": COMMON_BASE + LANG_ONLY + MTP_K3 + ["--moe-backend", "triton", "--mamba-ssm-cache-dtype", "float16"] + SCHED_CG,
        "env": {},
        "concurrencies": "8,32,64,96,128,256,384",
        "skip_temp1": False,
        "quality": False,
    }),
    ("exp09e_ultra_humming_fp16ssm_k2_langonly", {
        "desc": "Pure-Text Ceiling #3: Humming W8A16 + FP16 GDN SSM + MTP k=2 + lang-only + Sched/CG",
        "vllm_args": COMMON_BASE + LANG_ONLY + MTP_K2 + ["--moe-backend", "humming", "--mamba-ssm-cache-dtype", "float16"] + SCHED_CG,
        "env": {},
        "concurrencies": "32,64,96,128,256,384",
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
