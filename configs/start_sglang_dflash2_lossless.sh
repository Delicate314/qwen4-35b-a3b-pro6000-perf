{
  "nbformat": 4,
  "nbformat_minor": 5,
  "metadata": {
    "jupytext": {
      "executable": "/bin/bash",
      "main_language": "bash",
      "notebook_metadata_filter": "-all",
      "cell_metadata_filter": "-all",
      "text_representation": {
        "extension": ".sh",
        "format_name": "light"
      }
    }
  },
  "cells": [
    {
      "id": "feef289e",
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "source": "# Strictly Lossless 400-520+ tok/s Production Launcher for Qwen4-35B-A3B-FP8-Abliterated\n# Hardware: NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, SM120)\n# Precision: 100% original FP8 weights + BF16 KV cache + BF16 Indexer + FP32 GDN SSM + Lossless DFlash2 block verification (arXiv:2403.10444)\nset -euo pipefail\nexport CUDA_DEVICE_ORDER=PCI_BUS_ID",
      "outputs": []
    },
    {
      "id": "ecf17f2c",
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "source": "# Restore SM120-tuned Triton 3.8.0 MoE configs from Google Drive if needed\nSGL_CFG_DIR=\"/content/sglang_src/python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0\"\nDRV_CFG_DIR=\"/content/drive/MyDrive/qwen4_dflash2_models/triton_sm120_configs\"\nif [ -d \"$DRV_CFG_DIR\" ] && [ -d \"$SGL_CFG_DIR\" ]; then\n    cp -n \"$DRV_CFG_DIR\"/*.json \"$SGL_CFG_DIR\"/ 2>/dev/null || true\nfi",
      "outputs": []
    },
    {
      "id": "ca240526",
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "source": "exec /content/venv_sglang/bin/python -m sglang.launch_server \\\n  --model-path /content/models/qwen4-35b-a3b-fp8-abliterated \\\n  --served-model-name qwen4-35b-a3b-fp8-abliterated \\\n  --host 0.0.0.0 --port 8000 \\\n  --trust-remote-code \\\n  --tp-size 1 \\\n  --ple-offload-embedding \\\n  --mamba-ssm-dtype float32 \\\n  --kv-cache-dtype bf16 \\\n  --mm-attention-backend sdpa \\\n  --reasoning-parser qwen4 \\\n  --tool-call-parser qwen4 \\\n  --moe-runner-backend triton \\\n  --fp8-gemm-backend cutlass \\\n  --mamba-backend flashinfer \\\n  --speculative-algorithm DFLASH \\\n  --speculative-draft-model-path /content/models/qwen4-35b-a3b-dflash2-incoai \\\n  --speculative-dflash-block-size 8 \\\n  --speculative-draft-kv-cache-dtype bf16 \\\n  --speculative-draft-attention-backend triton \\\n  --speculative-use-block-verification \\\n  --mem-fraction-static 0.88 \\\n  --cuda-graph-max-bs-decode 32",
      "outputs": []
    }
  ]
}