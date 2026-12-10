#!/usr/bin/env bash
set -e
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_WORKER_MULTIPROC_METHOD=spawn
exec vllm serve /content/models/qwen4-35b-a3b-fp8-abliterated \
  --served-model-name qwen4-35b-a3b-fp8-abliterated \
  --host 0.0.0.0 \
  --port 8000 \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --max-model-len auto \
  --disable-flashinfer-autotune \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --mm-encoder-attn-backend TORCH_SDPA \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
