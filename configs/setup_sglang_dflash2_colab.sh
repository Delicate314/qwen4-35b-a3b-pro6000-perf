#!/bin/bash
# One-click bootstrap for SGLang main + DFlash2 strictly lossless stack on Colab RTX PRO 6000 (SM120, Driver 580 / CUDA 13.0)
# Automatically restores DFlash2 models, SM120-tuned Triton 3.8.0 MoE configs, and compiled FlashInfer cache from Google Drive if mounted.
set -euo pipefail

VENV_DIR="/content/venv_sglang"
SGL_SRC="/content/sglang_src"
DRV_DIR="/content/drive/MyDrive/qwen4_dflash2_models"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== [1/5] Creating isolated Python 3.12 venv at ${VENV_DIR} ==="
uv venv "${VENV_DIR}" --python 3.12 --clear

echo "=== [2/5] Installing sglang==1.0.0 (torch 2.14.1+cu130 + sglang-kernel 0.4.11 + prebuilt Rust .so) ==="
uv pip install --python "${VENV_DIR}/bin/python" "sglang==1.0.0" "huggingface_hub"

echo "=== [3/5] Upgrading to sglang main (native qwen4 reasoning/tool parsers + latest Qwen4/DFlash2 fixes) ==="
rm -rf "${SGL_SRC}"
git clone --depth 1 https://github.com/sgl-project/sglang.git "${SGL_SRC}"
uv pip install --python "${VENV_DIR}/bin/python" \
  "flashinfer_python[cu13]==0.7.6.post1" \
  "sgl-deep-gemm==0.3.0" \
  "sgl-deep-ep==0.1.3" \
  "sgl-deepseek-recipe==0.2.3" || true

# Preserve prebuilt Rust .so extensions from sglang==1.0.0 wheel so cargo is not required
SITE_SGL="${VENV_DIR}/lib/python3.12/site-packages/sglang"
for so in $(find "${SITE_SGL}" -name "*.so" 2>/dev/null); do
  rel="${so#${SITE_SGL}/}"
  mkdir -p "${SGL_SRC}/python/sglang/$(dirname "${rel}")"
  cp -f "${so}" "${SGL_SRC}/python/sglang/${rel}"
done
SGLANG_BUILD_RUST_EXTS=none uv pip install --python "${VENV_DIR}/bin/python" --no-deps -e "${SGL_SRC}/python"

# Patch SGLang main bug: protocol.py aliases reasoning_effort "off" -> "none",
# which Qwen4's chat template rejects (expects "off"/"low"/"high"/"xhigh").
python3 - <<'PYEOF'
p = "/content/sglang_src/python/sglang/srt/entrypoints/openai/serving_chat.py"
src = open(p, encoding="utf-8").read()
tgt = """            if request.chat_template_kwargs:
                extra_template_kwargs.update(request.chat_template_kwargs)"""
rep = """            if request.chat_template_kwargs:
                extra_template_kwargs.update(request.chat_template_kwargs)
            if (
                self.reasoning_parser == "qwen4"
                and "reasoning_effort" in extra_template_kwargs
            ):
                extra_template_kwargs["reasoning_effort"] = {
                    "none": "off",
                    "minimal": "low",
                    "medium": "high",
                    "max": "xhigh",
                    "ultra": "xhigh",
                }.get(
                    extra_template_kwargs["reasoning_effort"],
                    extra_template_kwargs["reasoning_effort"],
                )"""
if 'self.reasoning_parser == "qwen4"' not in src and tgt in src:
    open(p, "w", encoding="utf-8").write(src.replace(tgt, rep, 1))
    print("Patched SGLang Qwen4 reasoning_effort mapping.")
PYEOF

echo "=== [4/5] Restoring SM120 Triton 3.8.0 MoE configs & FlashInfer SM120 cache ==="
TRITON_CFG_DST="${SGL_SRC}/python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0"
mkdir -p "${TRITON_CFG_DST}"
if [ -d "${DRV_DIR}/triton_sm120_configs" ]; then
  cp -f "${DRV_DIR}/triton_sm120_configs"/*.json "${TRITON_CFG_DST}/"
elif [ -d "${SCRIPT_DIR}/sglang_triton_sm120" ]; then
  cp -f "${SCRIPT_DIR}/sglang_triton_sm120"/*.json "${TRITON_CFG_DST}/"
fi

if [ -d "${DRV_DIR}/flashinfer_cache/flashinfer" ]; then
  mkdir -p /root/.cache/sglang/.cache
  cp -ru "${DRV_DIR}/flashinfer_cache/flashinfer" /root/.cache/sglang/.cache/
  echo "Restored precompiled SM120 FlashInfer cache from Google Drive (skips ~7 min JIT compile)."
fi

echo "=== [5/5] Restoring or downloading DFlash2 draft model (incoai, 790 MB) ==="
mkdir -p /content/models
if [ -d "${DRV_DIR}/qwen4-35b-a3b-dflash2-incoai" ]; then
  cp -ru "${DRV_DIR}/qwen4-35b-a3b-dflash2-incoai" /content/models/
  echo "Restored incoai/Qwen4-35B-A3B-DFlash2 from Google Drive."
else
  "${VENV_DIR}/bin/python" -c "from huggingface_hub import snapshot_download; snapshot_download('incoai/Qwen4-35B-A3B-DFlash2', local_dir='/content/models/qwen4-35b-a3b-dflash2-incoai')"
fi

echo "=== Bootstrap complete! Launch with: bash ${SCRIPT_DIR}/start_sglang_dflash2_lossless.sh ==="
