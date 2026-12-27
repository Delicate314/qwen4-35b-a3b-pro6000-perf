#!/bin/bash
# Strictly Lossless FP8 Launcher for NVIDIA B300 SXM6 AC (275 GB HBM3e, SM103)
# Precision: 100% original FP8-Abliterated weights + GPU-resident 20B PLE + BF16 KV cache (4.36M tok) + Lossless DFlash2
# Key Advantage on B300 vs RTX PRO 6000:
#   - 275 GB HBM3e fits ALL 57 GB FP8 weights + 20B PLE on GPU with 4.36M BF16 KV tokens & 991 Mamba slots to spare!
#   - 7.03 TB/s HBM3e shrinks the FP8-vs-NVFP4 DRAM delta to just 0.67 ms/step (5.52 vs 4.85 ms/step).
# Performance (1x B300, VM-local):
#   - 6-task mean decode: 790.0 tok/s (2.92x FP8 AR baseline, 1.88x PRO 6000 NVFP4, only 11.6% behind B300 NVFP4!)
#   - Math: 1,253.5 tok/s | Python Coding: 883.1 tok/s | 15.3K Warm: 944.2 tok/s (84 ms TTFT)
#   - Concurrency: C=32 5,056 | C=64 7,126 | C=96 8,375 | C=128 9,156 tok/s (server peak 10,790 tok/s, 295 ms avg TTFT)
set -euo pipefail

WORK="${WORK:-/root/xxsyang/qwen4_b300_perf}"
VENV="${VENV:-${WORK}/venv_sglang}"
MODEL_PATH="${MODEL_PATH:-${WORK}/models/qwen4-35b-a3b-fp8-abliterated}"
DRAFT_PATH="${DRAFT_PATH:-${WORK}/models/qwen4-35b-a3b-dflash2-incoai}"
PORT="${PORT:-8000}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export SGLANG_CACHE_DIR="${WORK}/.cache/sglang"
export FLASHINFER_WORKSPACE_BASE="${WORK}/.cache/flashinfer"
export TRITON_CACHE_DIR="${WORK}/.cache/triton"

exec "${VENV}/bin/python" -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --served-model-name qwen4-35b-a3b-fp8-abliterated \
  --host 0.0.0.0 --port "${PORT}" \
  --trust-remote-code \
  --tp-size 1 \
  --no-ple-offload-embedding \
  --moe-runner-backend flashinfer_trtllm \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --mamba-backend flashinfer \
  --mamba-ssm-dtype bfloat16 \
  --kv-cache-dtype bf16 \
  --qsa-indexer-dtype fp8_e4m3 \
  --mm-attention-backend sdpa \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --enable-cache-report \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path "${DRAFT_PATH}" \
  --speculative-dflash-block-size 8 \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-draft-attention-backend triton \
  --speculative-use-block-verification \
  --chunked-prefill-size 8192 \
  --mem-fraction-static 0.85 \
  --cuda-graph-max-bs-decode 128 \
  --max-running-requests 128
