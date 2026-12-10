#!/usr/bin/env python3
"""
Batch 2 controlled single-variable ablations vs exp00_baseline:
  exp04c_moe_cutlass : --moe-backend cutlass
  exp04d_moe_humming : --moe-backend humming
  exp05a_mtp0        : No speculative decoding (k=0)
  exp05b_mtp1        : MTP num_speculative_tokens=1
  exp05c_mtp2        : MTP num_speculative_tokens=2
  exp05d_mtp4        : MTP num_speculative_tokens=4
  exp05e_mtp5        : MTP num_speculative_tokens=5
"""
import json
import os
import subprocess

BASE_NO_SPEC = [
    "--enable-prefix-caching",
    "--max-model-len", "auto",
    "--disable-flashinfer-autotune",
    "--kv-cache-dtype", "nvfp4",
    "--attention-config.indexer_kv_dtype", "fp8",
    "--mm-encoder-attn-backend", "TORCH_SDPA",
    "--enable-auto-tool-choice",
    "--tool-call-parser", "qwen4",
    "--reasoning-parser", "qwen4",
]

SPEC_K3 = ["--speculative-config", '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}']

EXPERIMENTS = [
    ("exp04c_moe_cutlass", {
        "desc": "MoE backend: vLLM CUTLASS (--moe-backend cutlass)",
        "vllm_args": BASE_NO_SPEC + SPEC_K3 + ["--moe-backend", "cutlass"],
        "env": {},
    }),
    ("exp04d_moe_humming", {
        "desc": "MoE backend: Humming (--moe-backend humming)",
        "vllm_args": BASE_NO_SPEC + SPEC_K3 + ["--moe-backend", "humming"],
        "env": {},
    }),
    ("exp05a_mtp0", {
        "desc": "No MTP speculative decoding (k=0)",
        "vllm_args": BASE_NO_SPEC,
        "env": {},
    }),
    ("exp05b_mtp1", {
        "desc": "MTP num_speculative_tokens=1",
        "vllm_args": BASE_NO_SPEC + ["--speculative-config", '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}'],
        "env": {},
    }),
    ("exp05c_mtp2", {
        "desc": "MTP num_speculative_tokens=2",
        "vllm_args": BASE_NO_SPEC + ["--speculative-config", '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}'],
        "env": {},
    }),
    ("exp05d_mtp4", {
        "desc": "MTP num_speculative_tokens=4",
        "vllm_args": BASE_NO_SPEC + ["--speculative-config", '{"method":"mtp","num_speculative_tokens":4,"index_share_for_mtp_iteration":true}'],
        "env": {},
    }),
    ("exp05e_mtp5", {
        "desc": "MTP num_speculative_tokens=5",
        "vllm_args": BASE_NO_SPEC + ["--speculative-config", '{"method":"mtp","num_speculative_tokens":5,"index_share_for_mtp_iteration":true}'],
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
