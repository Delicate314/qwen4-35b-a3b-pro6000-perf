#!/bin/bash
# Champion NVIDIA B300 SXM6 AC (275 GB HBM3e, SM103) Launcher (O3b — ReplaySSM + QSA TMA Bitmask Prefill + _compact_kv Early-Exit + MR=256)
# Hardware: 1x NVIDIA B300 SXM6 AC (SM103 / Blackwell Ultra, 275 GB HBM3e, 7.03 TB/s measured BW)
# Recommended SGLang kernel patch: configs/patches/sglang_b300_qsa_opt.patch
# Key Optimizations over A9 Baseline:
#   1. ReplaySSM Speculative Ring (`--enable-linear-replayssm-spec --linear-attn-verify-backend triton`):
#      Eliminates 9x BF16 GDN intermediate SSM state writes + _fused_mamba_state_scatter (9.10 -> 3.98 ms/step @ C=128, -56%)
#      and frees 30.23 GB of intermediate_ssm_state_cache (only 49% Mamba pool used even at C=256!).
#   2. QSA Kernel Patch (`configs/patches/sglang_b300_qsa_opt.patch`):
#      - Blackwell zero-copy TMA Bitmask Block-Sparse Prefill: cuts 14.5K QSA prefill 48.17 -> 35.49 ms (-26.3%)
#      - _compact_kv visible_page_size early-exit: cuts C=128 KV gather 6.54 -> 1.19 ms/step (-81.8%, 5.48x faster)
#   3. Single-Chunk 16K Prefill (`--chunked-prefill-size 16384 --max-prefill-tokens 32768`):
#      Halves MoE weight reloads on 15K prompts (44.5 -> 23.1 GB) and boosts NVFP4 MoE Prefill MFU 25.3% -> 29.0% (+14.3%).
#   4. MR=256 / CG=256 Scaling (`--mem-fraction-static 0.78`):
#      Unlocks C=256 CUDA-graphed serving (16,700 tok/s wall / 18,206 tok/s server peak, 100.5 tok/s/user, 0 errors).
#   5. Strict BF16 KV cache (beats fp4_e4m3_block16 by 2.0x @ C=1, 1.77x @ 15K Prefill, 1.42x @ C=128 with zero KV quant loss).
# Performance (1x B300, VM-local, verified exact on math_t0 & 15K NIAH):
#   - C=1: 746.7 tok/s sweep (math_t0 1,434.3 tok/s, 6-task mean 850.6–875.9 tok/s)
#   - 15.3K Cold Prefill: 267.4–272.9 ms E2E TTFT | 154.6 ms pure GPU busy (93.8K tok/s, 19.9% mixed / 25.5% BF16-eq MFU)
#   - Concurrency (Wall): C=32 6,633 (+15%) | C=96 12,302 (+33%) | C=128 13,602 (+30%, peak 16,438) | C=256 16,700 (+60%, peak 18,206 tok/s)
set -euo pipefail

WORK="${WORK:-/root/xxsyang/qwen4_b300_perf}"
VENV="${VENV:-${WORK}/venv_sglang}"
MODEL_PATH="${MODEL_PATH:-${WORK}/models/qwen4-35b-a3b-nvfp4}"
DRAFT_PATH="${DRAFT_PATH:-${WORK}/models/qwen4-35b-a3b-dflash2-incoai}"
MOE_BACKEND="${MOE_BACKEND:-flashinfer_cutedsl}"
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
  --linear-attn-verify-backend triton \
  --enable-linear-replayssm-spec \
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
  --chunked-prefill-size 16384 \
  --max-prefill-tokens 32768 \
  --mem-fraction-static 0.78 \
  --cuda-graph-max-bs-decode 256 \
  --max-running-requests 256
