#!/bin/bash
# Champion NVIDIA B300 SXM6 AC (275 GB HBM3e, SM103) Launcher
# Config: O8b — Hybrid Dual-Path Fused NVFP4 MoE (MIN_TOKENS=4096) + 16K Extend AutoTuner
#         + ReplaySSM Speculative Ring + QSA TMA Bitmask Prefill + _compact_kv Early-Exit + MR=256 (Strict BF16 KV)
# Hardware: 1x NVIDIA B300 SXM6 AC (SM103 / Blackwell Ultra, 275 GB HBM3e, 7.03 TB/s measured BW)
# Required SGLang kernel patches (on top of sglang main 17ca0507):
#   1. configs/patches/sglang_b300_qsa_opt.patch
#   2. configs/patches/sglang_b300_hybrid_megamoe_opt.patch
# Key Optimizations over A9 Baseline:
#   1. Single-GPU Hybrid Dual-Path Fused NVFP4 MoE (`SGLANG_B300_HYBRID_NOSWAP_MOE=1`, `MIN_TOKENS=4096`) + `SGLANG_FLASHINFER_AUTOTUNE_EXTEND=1`:
#      - Routes Decode (M < 4096, C=1..256) to AutoTuned swap_ab=True (12.5us @ M=8, 90.6us @ M=2048).
#      - Routes Prefill (M >= 4096) to swap_ab=False + FusedAct + FusedFinalize, eliminating standalone moe_finalize
#        and slashing 14.5K 40L NVFP4 MoE core 18.53 -> 11.07 ms (-40.3%, 1.67x faster; 39.1% Spec / 50.9% Emp NVFP4 MFU!).
#      - Outperforms single-GPU FlashInfer MoEEpMegaLayer (O7) by 1.65x @ C=1, 1.15-1.23x @ C=32..128, and 3.94x @ 14.5K Prefill.
#   2. ReplaySSM Speculative Ring (`--enable-linear-replayssm-spec --linear-attn-verify-backend triton`):
#      Eliminates 9x BF16 GDN intermediate SSM state writes + scatter (9.10 -> 3.98 ms/step @ C=128, -56%)
#      and frees 30.23 GB of intermediate_ssm_state_cache.
#   3. QSA Kernel Patch (`sglang_b300_qsa_opt.patch`):
#      - Blackwell zero-copy TMA Bitmask Block-Sparse Prefill: cuts 14.5K QSA prefill 48.17 -> 35.49-35.71 ms (-26%).
#      - _compact_kv visible_page_size early-exit: cuts C=128 KV gather 6.54 -> 1.19 ms/step (-81.8%, 5.48x).
#   4. Single-Chunk 16K Prefill + MR=256 / CG=256 (`--mem-fraction-static 0.68`, ~2.74M BF16 KV tokens free):
#      Leaves 61 GB headroom for 16384-token extend autotuning while unlocking C=256 CUDA-graphed serving.
# Verified Performance (1x B300, VM-local, exact on math_t0=42,373 & 15K NIAH=948271):
#   - C=1: 878.8 tok/s 6-task mean (math_t0 1,421-1,441, longctx_warm 1,132 tok/s; 4.39ms GPU busy/step)
#   - 14.5K-15.3K Cold Prefill: 147.3 ms pure GPU busy (98.5K tok/s, 20.8% mixed / 27.1% emp / 26.7% BF16-eq MFU; MoE 39.1% Spec / 50.9% Emp MFU)
#   - Concurrency (Wall / Peak):
#       C=32:  6,773-7,148 (+24% vs A9) | C=64:  9,586-9,854 (+23% vs A9) | C=128: 13,574 wall / 18,158 peak
#       C=192: 15,093 wall / 21,391 peak | C=256: 16,456 wall / 23,445 tok/s server peak (+86.6% vs A9!, 0 errors)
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
export SGLANG_B300_HYBRID_NOSWAP_MOE=1
export SGLANG_B300_HYBRID_NOSWAP_MOE_MIN_TOKENS=4096
export SGLANG_FLASHINFER_AUTOTUNE_EXTEND=1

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
  --mem-fraction-static 0.68 \
  --cuda-graph-max-bs-decode 256 \
  --max-running-requests 256
