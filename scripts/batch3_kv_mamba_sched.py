#!/usr/bin/env python3
"""
Batch 3 controlled single-variable ablations vs exp00_baseline:
  exp06a_kv_fp8           : --kv-cache-dtype fp8
  exp06b_kv_auto          : --kv-cache-dtype auto (BF16)
  exp06c_mamba_fp16       : --mamba-ssm-cache-dtype float16 (2x smaller GDN SSM state!)
  exp06d_mamba_bf16       : --mamba-ssm-cache-dtype bfloat16 (2x smaller GDN SSM state!)
  exp06e_no_prefix_cache  : --no-enable-prefix-caching (eliminates Mamba checkpoint blocks)
  exp07a_sched_cg         : gpu_mem=0.95, max_num_batched_tokens=16384, max_num_seqs=512, CG capture up to 2048/256
  exp07b_gdn_triton       : VLLM_GDN_DECODE_KERNEL=triton
"""
import json
import os
import subprocess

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


def replace_flag(args, flag, new_val=None, remove=False):
    out = []
    i = 0
    while i < len(args):
        if args[i] == flag:
            if remove:
                i += 1 if new_val is None else 2
            else:
                out.append(flag)
                out.append(new_val)
                i += 2
        else:
            out.append(args[i])
            i += 1
    return out


EXPERIMENTS = [
    ("exp06a_kv_fp8", {
        "desc": "KV cache dtype: fp8 (vs nvfp4 baseline)",
        "vllm_args": replace_flag(BASE_ARGS, "--kv-cache-dtype", "fp8"),
        "env": {},
    }),
    ("exp06b_kv_auto", {
        "desc": "KV cache dtype: auto/bf16 (vs nvfp4 baseline)",
        "vllm_args": replace_flag(BASE_ARGS, "--kv-cache-dtype", "auto"),
        "env": {},
    }),
    ("exp06c_mamba_fp16", {
        "desc": "Mamba GDN SSM state dtype: float16 (2x smaller state & BW)",
        "vllm_args": BASE_ARGS + ["--mamba-ssm-cache-dtype", "float16"],
        "env": {},
    }),
    ("exp06d_mamba_bf16", {
        "desc": "Mamba GDN SSM state dtype: bfloat16 (2x smaller state & BW)",
        "vllm_args": BASE_ARGS + ["--mamba-ssm-cache-dtype", "bfloat16"],
        "env": {},
    }),
    ("exp06e_no_prefix_cache", {
        "desc": "Disable prefix caching (--no-enable-prefix-caching)",
        "vllm_args": replace_flag(BASE_ARGS, "--enable-prefix-caching", remove=True) + ["--no-enable-prefix-caching"],
        "env": {},
    }),
    ("exp07a_sched_cg", {
        "desc": "Scheduler & CG tuning: gpu-mem=0.95, batched=16384, seqs=512, decode_cg_reqs=256",
        "vllm_args": BASE_ARGS + [
            "--gpu-memory-utilization", "0.95",
            "--max-num-batched-tokens", "16384",
            "--max-num-seqs", "512",
            "--compilation-config", '{"cudagraph_mode":"FULL_AND_PIECEWISE","max_cudagraph_capture_size":2048,"max_decode_cudagraph_capture_requests":256}',
        ],
        "env": {},
    }),
    ("exp07b_gdn_triton", {
        "desc": "GDN spec-decode kernel: Triton (VLLM_GDN_DECODE_KERNEL=triton)",
        "vllm_args": BASE_ARGS,
        "env": {"VLLM_GDN_DECODE_KERNEL": "triton"},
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
