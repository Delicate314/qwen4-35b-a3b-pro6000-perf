#!/bin/bash
# One-click backend switcher for Qwen4-35B-A3B-FP8-Abliterated on Colab RTX PRO 6000 (port 8000).
# Usage:
#   bash switch_backend.sh sglang-nvfp4      # Fastest C=1..32 NVFP4 Marlin W4A16 + GPU PLE + DFlash2 (100 steps/s, up to 670 tok/s, C=32 3.9K)
#   bash switch_backend.sh sglang-lossless   # Strictly lossless FP8 330-557 tok/s C=1 (BF16 KV 1.22M + FP32 GDN + DFlash2)
#   bash switch_backend.sh vllm-balanced     # All-around multimodal high-concurrency (C=1 277 / C=256 7,954 / steady 9,653 tok/s)
#   bash switch_backend.sh vllm-fp32-c1      # Strict FP32-SSM vLLM latency (C=1 283-305 / C=256 4,481 tok/s)
#   bash switch_backend.sh vllm-c256-triton  # Multimodal max C=256/304 (8,100-8,355 tok/s)
#   bash switch_backend.sh vllm-10k-textonly # Pure-text 10.8K steady-state ceiling (C=448 9,251 wall / 10,813 steady)
#   bash switch_backend.sh vllm-baseline     # Original pre-optimization baseline
set -euo pipefail

MODE="${1:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case "$MODE" in
  sglang-nvfp4)     TARGET="${SCRIPT_DIR}/start_sglang_nvfp4_dflash2.sh"; LOG="/content/sglang_live.log" ;;
  sglang-lossless)  TARGET="${SCRIPT_DIR}/start_sglang_dflash2_lossless.sh"; LOG="/content/sglang_live.log" ;;
  vllm-balanced)    TARGET="${SCRIPT_DIR}/start_vllm_production_balanced.sh"; LOG="/content/vllm.log" ;;
  vllm-fp32-c1)     TARGET="${SCRIPT_DIR}/start_vllm_max_c1_latency.sh"; LOG="/content/vllm.log" ;;
  vllm-c256-triton) TARGET="${SCRIPT_DIR}/start_vllm_max_c256_triton.sh"; LOG="/content/vllm.log" ;;
  vllm-10k-textonly) TARGET="${SCRIPT_DIR}/start_vllm_max_throughput_10k.sh"; LOG="/content/vllm.log" ;;
  vllm-baseline)    TARGET="${SCRIPT_DIR}/start_vllm_original_baseline.sh"; LOG="/content/vllm.log" ;;
  *)
    echo "Usage: $0 {sglang-nvfp4|sglang-lossless|vllm-balanced|vllm-fp32-c1|vllm-c256-triton|vllm-10k-textonly|vllm-baseline}"
    exit 1
    ;;
esac

echo "[1/3] Stopping any running vLLM / SGLang server..."
pkill -f 'sglang.launch_server|sglang::|vllm serve|EngineCore' || true
for _ in $(seq 1 30); do
  MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')
  if [ "${MEM:-99999}" -lt 1000 ]; then
    echo "GPU memory cleared (${MEM} MiB)."
    break
  fi
  sleep 1
done

echo "[2/3] Launching ${MODE} (${TARGET}) -> ${LOG} ..."
chmod +x "${TARGET}"
nohup bash "${TARGET}" > "${LOG}" 2>&1 < /dev/null &
PID=$!
echo "${PID}" > /content/active_server.pid
echo "Started PID=${PID}. Waiting for http://127.0.0.1:8000/health ..."

for i in $(seq 1 180); do
  if ! kill -0 "${PID}" 2>/dev/null; then
    echo "ERROR: Server PID ${PID} exited early. Tail of ${LOG}:"
    tail -n 30 "${LOG}"
    exit 1
  fi
  if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "[3/3] READY! ${MODE} healthy on 0.0.0.0:8000 in ${i}s."
    exit 0
  fi
  sleep 1
done

echo "TIMEOUT waiting for health. Tail of ${LOG}:"
tail -n 30 "${LOG}"
exit 1
