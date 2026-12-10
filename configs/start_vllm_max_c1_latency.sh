#!/usr/bin/env bash
# Maximum C=1 Single-Stream Latency & Strict FP32 GDN SSM Champion (exp08a_lossless_triton_k3)
# - C=1: 282.8 tok/s avg, 305.0 tok/s peak (9.639 ms/step, 24.0 ms TTFT)
# - Strict FP32 GDN SSM state (zero SSM quantization) + SM120 tuned Triton FP8 MoE
# - C=96: 4,316.8 tok/s, C=256: 4,480.5 tok/s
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
  --moe-backend triton \
  --gpu-memory-utilization 0.96 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 512 \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","max_decode_cudagraph_capture_requests":256}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
