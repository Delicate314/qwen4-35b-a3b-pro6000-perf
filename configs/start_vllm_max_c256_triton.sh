#!/usr/bin/env bash
# Maximum Multimodal C=256/304 & 8K Prefill Champion (exp10a_triton_fp16ssm_k2_mm)
# - C=1: 266.8 tok/s avg (284.1 peak, 8.377 ms/step), 8K Prefill: 31,087 tok/s
# - C=256: 8,099.9 tok/s (+104.6%, TTFT 1.23s), C=304: 8,354.5 tok/s (9,628.5 tok/s steady-state)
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
  --mamba-ssm-cache-dtype float16 \
  --gpu-memory-utilization 0.96 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 512 \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","max_decode_cudagraph_capture_requests":320}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}'
