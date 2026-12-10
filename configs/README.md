# Deployment Configs — Two Production Stacks for RTX PRO 6000 Blackwell (96 GB, SM120)

All scripts listen on `0.0.0.0:8000`, expose `--served-model-name qwen4-35b-a3b-fp8-abliterated`, and enable native `qwen4` reasoning + tool-call parsers for seamless `dsh` compatibility.

## Stack 1: SGLang `main` + DFlash2 (Fastest Single-Stream & Low-Concurrency `C=1..32`)

Two ready-to-run launchers sharing the same isolated Python 3.12 venv (`/content/venv_sglang`) and `dsh`-compatible model alias:

- **`start_sglang_nvfp4_dflash2.sh`** — **Max-speed NVFP4 Champion (Live Default)**: `RadixArk/Qwen4-35B-A3B-NVFP4` (experts-only NVFP4 weights × exact BF16 activations via `--moe-runner-backend marlin` W4A16) + `--no-ple-offload-embedding` (all 20B FP8 PLE on GPU VRAM, zero breakable CUDA graph!) + FlashInfer GDN BF16 + `BF16` KV cache (`792K` tokens) + FP8 QSA Indexer + `incoai` DFlash2 + `--enable-cache-report`. Reaches **9.97 ms/step (`100.3 steps/s`)**, **670 tok/s** math, **523 tok/s** @ 15.3K context, **295 tok/s** ZH creative `T=1.0`, and **3,903 tok/s** at `C=32` (`131 ms` TTFT).
- **`start_sglang_dflash2_lossless.sh`** — **Strictly Lossless FP8 Champion**: `FP8-Abliterated` target + `BF16` KV Cache (`1.22M` tokens) + `FP32` GDN SSM + exact lossless DFlash2 block verification (`arXiv:2403.10444`) + `--enable-cache-report` (GSM8K `519.5 tok/s`, math `596.7 tok/s`, 91K Radix hit `359.1 tok/s` / `399 ms` TTFT).
- **`setup_sglang_dflash2_colab.sh`** — One-click Colab bootstrap (creates Python 3.12 `/content/venv_sglang`, preserves Rust `.so` extensions, installs `sglang main`, restores DFlash2 models + SM120 Triton configs + precompiled FlashInfer cache from Google Drive).
- **`sglang_triton_sm120/`** — Custom RTX PRO 6000 Blackwell (SM120, 99 KiB shared-memory safe) Triton 3.8.0 `E=256, N=512, block_shape=[128,128]` MoE configs (`up/gate` and `_down`).

## Stack 2: vLLM `0.35.0rc1` (High-Concurrency `4,480–10,813 tok/s`)

Best for multi-user serving & batch concurrency (`C=32..448`).

- **`start_vllm_production_balanced.sh`** — All-around multimodal high-concurrency (`exp10b`: `Humming W8A16 + FP16 GDN SSM + MTP k=2 + CG320` → `C=1` `277 tok/s`, `C=256` `7,954 tok/s`, `C=304` steady-state `9,653 tok/s`).
- **`start_vllm_max_c1_latency.sh`** — Strict `FP32` GDN SSM vLLM profile (`exp08a`: `Triton + FP32 GDN SSM + MTP k=3` → `C=1` `283–305 tok/s`, `C=256` `4,481 tok/s`).
- **`start_vllm_max_c256_triton.sh`** — Multimodal max `C=256/304` (`exp10a`: `Triton + FP16 GDN SSM + MTP k=2` → `C=256` `8,100 tok/s`, `C=304` `8,355 tok/s`).
- **`start_vllm_max_throughput_10k.sh`** — Pure-text `10.8K` throughput ceiling (`exp10d`: `Humming + FP16 GDN SSM + MTP k=1 + --language-model-only` → `C=448` `9,251` wall / `10,813` steady-state).
- **`start_vllm_original_baseline.sh`** — Original pre-optimization baseline preserved for reference.

## One-Click Switching on Colab (`switch_backend.sh`)

```bash
# Switch to fastest NVFP4 Marlin W4A16 + GPU PLE + DFlash2 (100 steps/s, up to 670 tok/s C=1, 3.9K C=32)
bash configs/switch_backend.sh sglang-nvfp4

# Switch to strictly lossless FP8-Abliterated SGLang + DFlash2 (C=1..16)
bash configs/switch_backend.sh sglang-lossless

# Switch to high-concurrency vLLM (C=64..304, up to 9.6K steady-state)
bash configs/switch_backend.sh vllm-balanced

# Switch to strict FP32-SSM vLLM (C=1 305 tok/s, C=256 4.5K tok/s)
bash configs/switch_backend.sh vllm-fp32-c1
```
