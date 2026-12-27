#!/bin/bash
# Champion NVIDIA B300 SXM6 AC (275 GB HBM3e, SM103) Launcher — NVFP4 + CuTe-DSL MoE + GPU PLE + FlashInfer GDN BF16 + DFlash2
# Hardware: 1x NVIDIA B300 SXM6 AC (SM103 / Blackwell Ultra, 275 GB HBM3e, 7.03 TB/s measured BW)
# Key SM120 -> SM103 Changes vs RTX PRO 6000:
#   1. Replace `--moe-runner-backend marlin` (SM120 W4A16) with `flashinfer_cutedsl` (or `flashinfer_trtllm` for faster cold boot):
#      +19% single-stream decode (894 vs 751 tok/s), +30% @ C=32 (5,761 vs 4,453 tok/s), 10,430 tok/s @ C=128.
#   2. Raise `--cuda-graph-max-bs-decode 128` and `--max-running-requests 128` to unlock 275 GB HBM3e concurrency
#      (avoids C=64 eager fallback cliff and SGLang's default 48-request cap; 4.81M BF16 KV tokens + 1,069 Mamba slots).
#   3. Keep GPU-resident 20B PLE (`--no-ple-offload-embedding`), FlashInfer GDN BF16, FP8 QSA Indexer, and lossless DFlash2.
# Performance (1x B300, VM-local):
#   - 6-task mean decode: 894.0 tok/s (E2E 773.4 tok/s), 4.90 ms/step (204 Hz)
#   - Math: 1,464.6 tok/s | Python Coding: 1,070.8 tok/s | 15.3K Cold Prefill: 291 ms (52.4K tok/s) | Warm: 927.7 tok/s (88 ms TTFT)
#   - Concurrency: C=16 3,993 | C=32 5,761 | C=64 8,008 | C=96 9,254 | C=128 10,430 tok/s (246 ms avg TTFT, 0 errors)
set -euo pipefail

WORK="${WORK:-/root/xxsyang/qwen4_b300_perf}"
VENV="${VENV:-${WORK}/venv_sglang}"
MODEL_PATH="${MODEL_PATH:-${WORK}/models/qwen4-35b-a3b-nvfp4}"
DRAFT_PATH="${DRAFT_PATH:-${WORK}/models/qwen4-35b-a3b-dflash2-incoai}"
MOE_BACKEND="${MOE_BACKEND:-flashinfer_cutedsl}" # Or flashinfer_trtllm (boots faster without CuTe-DSL JIT, 10,130 tok/s @ C=128)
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
  --moe-runner-backend "${MOE_BACKEND}" \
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
