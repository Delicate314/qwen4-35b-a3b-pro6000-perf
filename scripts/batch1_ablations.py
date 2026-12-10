#!/usr/bin/env python3
"""
Batch 1 controlled single-variable ablations vs exp00_baseline:
  exp01_engram_gpu   : --engram-config '{"cpu_offload":false}'
  exp01b_engram_thp  : --engram-config '{"cpu_offload":true,"use_thp":true}'
  exp02_fi_autotune  : remove --disable-flashinfer-autotune
  exp03_lang_only    : --language-model-only (drop vision encoder)
  exp04a_moe_triton  : --moe-backend triton
  exp04b_moe_marlin  : --moe-backend marlin
"""
import json
import os
import subprocess
import sys

BASE_ARGS = [
    "--enable-prefix-caching",
    "--max-model-len", "auto",
    "--disable-flashinfer-autotune",
    "--kv-cache-dtype", "nvfp4",
    "--attention-config.indexer_kv_dtype", "fp8",
    "--mm-encoder-attn-backend", "TORCH_SDPA",
    "--enable-auto-tool-choice",
    "--tool-call-parser", "qwen4",
    "--reasoning-parser", "qwen4",
    "--speculative-config", '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}',
]


def without_flag(args, flag, has_val=False):
    out = []
    i = 0
    while i < len(args):
        if args[i] == flag:
            i += 2 if has_val else 1
        else:
            out.append(args[i])
            i += 1
    return out


EXPERIMENTS = [
    ("exp01_engram_gpu", {
        "desc": "PLE N-gram table resident in GPU VRAM (cpu_offload=false)",
        "vllm_args": BASE_ARGS + ["--engram-config", '{"cpu_offload":false}'],
        "env": {},
    }),
    ("exp01b_engram_thp", {
        "desc": "PLE N-gram CPU offload with Transparent Huge Pages (use_thp=true)",
        "vllm_args": BASE_ARGS + ["--engram-config", '{"cpu_offload":true,"use_thp":true}'],
        "env": {},
    }),
    ("exp02_fi_autotune", {
        "desc": "Enable FlashInfer autotune (remove --disable-flashinfer-autotune)",
        "vllm_args": without_flag(BASE_ARGS, "--disable-flashinfer-autotune"),
        "env": {},
    }),
    ("exp03_lang_only", {
        "desc": "Text-only mode (--language-model-only, drop vision tower)",
        "vllm_args": without_flag(BASE_ARGS, "--mm-encoder-attn-backend", has_val=True) + ["--language-model-only"],
        "env": {},
    }),
    ("exp04a_moe_triton", {
        "desc": "MoE backend: TritonExperts (--moe-backend triton)",
        "vllm_args": BASE_ARGS + ["--moe-backend", "triton"],
        "env": {},
    }),
    ("exp04b_moe_marlin", {
        "desc": "MoE backend: Marlin W8A16 Experts (--moe-backend marlin)",
        "vllm_args": BASE_ARGS + ["--moe-backend", "marlin"],
        "env": {},
    }),
]

os.makedirs("/content/exp_configs", exist_ok=True)

for tag, cfg in EXPERIMENTS:
    cfg_path = f"/content/exp_configs/{tag}.json"
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"\n============================================================", flush=True)
    print(f"RUNNING {tag}: {cfg['desc']}", flush=True)
    print(f"============================================================", flush=True)
    cmd = [
        "python3", "/content/run_exp.py",
        "--tag", tag,
        "--args-file", cfg_path,
        "--concurrencies", "32,64,96,128,256",
        "--prefill-lens", "128,2048,8192",
        "--skip-temp1",
        "--startup-timeout", "420",
    ]
    res = subprocess.run(cmd)
    print(f"[{tag}] exit_code={res.returncode}", flush=True)
