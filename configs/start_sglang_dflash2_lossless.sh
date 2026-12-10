#!/bin/bash
# Strictly Lossless 400-557 tok/s Production Launcher for Qwen4-35B-A3B-FP8-Abliterated
# Hardware: NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, SM120)
# Precision: 100% original FP8 weights + BF16 KV cache (1.22M tok) + BF16 Indexer + FP32 GDN SSM + Lossless DFlash2 block verification (arXiv:2403.10444)
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# Restore SM120-tuned Triton 3.8.0 MoE configs from Google Drive if needed
SGL_CFG_DIR="/content/sglang_src/python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0"
DRV_CFG_DIR="/content/drive/MyDrive/qwen4_dflash2_models/triton_sm120_configs"
if [ -d "$DRV_CFG_DIR" ] && [ -d "$SGL_CFG_DIR" ]; then
    cp -n "$DRV_CFG_DIR"/*.json "$SGL_CFG_DIR"/ 2>/dev/null || true
fi

exec /content/venv_sglang/bin/python -m sglang.launch_server \
  --model-path /content/models/qwen4-35b-a3b-fp8-abliterated \
  --served-model-name qwen4-35b-a3b-fp8-abliterated \
  --host 0.0.0.0 --port 8000 \
  --trust-remote-code \
  --tp-size 1 \
  --ple-offload-embedding \
  --mamba-ssm-dtype float32 \
  --kv-cache-dtype bf16 \
  --mm-attention-backend sdpa \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --enable-cache-report \
  --moe-runner-backend triton \
  --fp8-gemm-backend cutlass \
  --mamba-backend flashinfer \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path /content/models/qwen4-35b-a3b-dflash2-incoai \
  --speculative-dflash-block-size 8 \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-draft-attention-backend triton \
  --speculative-use-block-verification \
  --mem-fraction-static 0.88 \
  --cuda-graph-max-bs-decode 32
