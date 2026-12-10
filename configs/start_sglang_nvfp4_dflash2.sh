#!/bin/bash
# Champion NVFP4 (Marlin W4A16 + GPU-Resident 20B PLE + FlashInfer GDN BF16 + DFlash2) Launcher
# Hardware: NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, SM120)
# Precision: Experts-only NVFP4 weights (group_size=16) x exact BF16 activations (Marlin W4A16)
#            + Unquantized BF16 attention/shared-expert/router/lm_head
#            + FP8 GPU-resident PLE + BF16 KV cache (792K tok) + BF16 GDN SSM + FP8 QSA Indexer
#            + Lossless DFlash2 block verification (arXiv:2403.10444)
# Performance: 9.97 ms/step (100.3 steps/s), 670 tok/s math, 523 tok/s @ 15.3K ctx,
#              295 tok/s ZH creative T=1.0, C=32 3,903 tok/s (131 ms TTFT)
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID

exec /content/venv_sglang/bin/python -m sglang.launch_server \
  --model-path /content/models/qwen4-35b-a3b-nvfp4 \
  --served-model-name qwen4-35b-a3b-fp8-abliterated \
  --host 0.0.0.0 --port 8000 \
  --trust-remote-code \
  --tp-size 1 \
  --no-ple-offload-embedding \
  --moe-runner-backend marlin \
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
  --speculative-draft-model-path /content/models/qwen4-35b-a3b-dflash2-incoai \
  --speculative-dflash-block-size 8 \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-draft-attention-backend triton \
  --speculative-use-block-verification \
  --chunked-prefill-size 8192 \
  --mem-fraction-static 0.85 \
  --cuda-graph-max-bs-decode 32
