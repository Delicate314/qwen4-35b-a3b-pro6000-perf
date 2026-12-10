#!/usr/bin/env bash
# Production All-Around Champion (exp10b_humming_fp16ssm_k2_mm) — DEPLOYED LIVE ON pro6000
# - Full multimodal + tool-call + reasoning + prefix-caching support
# - C=1: 276.7 tok/s avg (290.2 peak, 8.405 ms/step, 26.1 ms TTFT) [t=1: 254.4 avg]
# - C=96: 5,405.6 tok/s (+41.3%), C=256: 7,953.8 tok/s (+100.9%, TTFT 1.30s)
# - C=304: 8,196.4 tok/s wall-time (9,653.0 tok/s steady-state)
# - Quality: 4/4 PASS (math, Python, 11.6K NIAH exact recall, qwen4 tool calling)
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
  --moe-backend humming \
  --mamba-ssm-cache-dtype float16 \
  --gpu-memory-utilization 0.96 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 512 \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","max_decode_cudagraph_capture_requests":320}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}'
