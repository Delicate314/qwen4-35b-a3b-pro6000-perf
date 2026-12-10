#!/usr/bin/env bash
# Extreme Pure-Text Throughput Ceiling (exp10d_humming_fp16ssm_k1_langonly)
# - C=1: 254.2 tok/s (7.033 ms/step, 24.3 ms TTFT)
# - C=256: 7,972.7 tok/s (TTFT 1.27s), C=384: 8,944.4 tok/s (TTFT 1.74s)
# - C=448: 9,250.9 tok/s wall-time | 10,812.6 tok/s steady-state decode!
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
  --language-model-only \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --moe-backend humming \
  --mamba-ssm-cache-dtype float16 \
  --gpu-memory-utilization 0.96 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 512 \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","max_decode_cudagraph_capture_requests":320}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}'
