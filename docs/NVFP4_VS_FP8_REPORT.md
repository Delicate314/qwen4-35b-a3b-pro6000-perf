# Qwen4-35B-A3B NVFP4 + DFlash2 vs. Strictly Lossless FP8 on NVIDIA RTX PRO 6000 Blackwell (SM120)

This report documents the controlled **NVFP4 (`RadixArk/Qwen4-35B-A3B-NVFP4`) + SGLang `main` + DFlash2** optimization campaign on a single **NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB GDDR7, SM120)**, compared apples-to-apples against our strictly lossless FP8 + DFlash2 champion (`sgl12`).

## 1. Architecture & Precision Profile of `RadixArk/Qwen4-35B-A3B-NVFP4`

Contrary to uniform 4-bit quantization, `RadixArk/Qwen4-35B-A3B-NVFP4` (NVIDIA ModelOpt calibrated) uses an **experts-only mixed-precision recipe**:

- **40 MoE routed expert layers (`layers.0..39.mlp.experts`)**: NVFP4 weights (`group_size=16`, FP8 block scales).
- **20B PLE N-gram embedding (`layers.1.ple.ple_embedding.ngram_embedding`)**: FP8 (`~20 GB`).
- **All sensitive backbone modules**: **100% unquantized BF16** (`lm_head`, `embed_tokens`, all 30 GDN linear-attention layers, all 10 QSA sparse-attention layers, shared experts, MoE routers, hyper-connection mixers, norms).
- **Crucial SM120 execution discovery (`--moe-runner-backend marlin`)**:
  - SGLang's `auto` default on SM120 selects `flashinfer_cutlass` (W4A4: 4-bit weights × 4-bit dynamically quantized activations).
  - Explicitly selecting `--moe-runner-backend marlin` runs **W4A16 (NVFP4 weights × exact BF16 activations)** — which **eliminates 4-bit activation quantization noise** AND is **faster** at both `C=1` DFlash2 decode (`9.97 ms/step` vs `10.66 ms/step`, `+11%` math / `+22%` creative) and `C=32` (`3,903` vs `3,863 tok/s`).
- **Crucial 96 GB VRAM breakthrough (`--no-ple-offload-embedding`)**:
  - Under FP8 (`~57 GB` total), the 20B PLE table had to be offloaded to host RAM, forcing SGLang to split decode execution via `breakable_cuda_graph` at Layer 2 (`_breakable_ple_forward`).
  - Under NVFP4 (`42.41 GB` total weights **including all 20B FP8 PLE on GPU VRAM**), `--no-ple-offload-embedding` keeps 100% of weights + PLE on GPU with **zero CPU-GPU PCIe lookup stalls**, an **unbroken single CUDA graph**, and **792,448 tokens of exact BF16 KV cache** (`--mem-fraction-static 0.85`).

---

## 2. Controlled Experiment Matrix (`Exp1` – `Exp2D` vs. `FP8-Lossless`)

All A/B latency runs used the identical 6-task streaming suite (`scripts/bench_fp8_vs_nvfp4_ab.py`) through the local `127.0.0.1:8000` tunnel; concurrency runs (`C=1, 8, 32`) ran directly on `pro6000` VM localhost.

| Config | Weights / MoE Backend | PLE | GDN / SSM | KV / QSA Indexer | Draft Model | Step Latency (`C=1`) | 6-Task Mean Decode | `math_t0` | `code_t0` | `pelican_zh_t1` | `pelican_zh_t0` | `longctx_warm` (15.3K) | VM `C=1 / C=8 / C=32` | Status |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`sgl12` (FP8 Lossless)** | FP8 / SM120 Triton W8A8 | Host RAM | Triton / FP32 | BF16 (1.22M) / BF16 | `incoai` | 12.3 ms (`81 Hz`) | 376.6 tok/s | 596.7 | 415.5 | 242.3 | 248.2 | 413.9 | ~520 / — / ~2,100 | Lossless Champion |
| **`Exp1`** | NVFP4 / `flashinfer_cutlass` W4A4 | Host RAM | Triton / FP32 | BF16 (1.78M) / FP8 | `incoai` | 11.3 ms (`88 Hz`) | OOM @ 15K | 585.0 | 356.2 | 258.6 | 249.1 | OOM (`0.88`) | — | OOM (`0.50 GiB` free) |
| **`Exp2A` (CHAMPION)** | **NVFP4 / `marlin` W4A16** | **GPU VRAM** | **FlashInfer / BF16** | **BF16 (792K) / FP8** | **`incoai`** | **9.97 ms (`100.3 Hz`)** | **419.8 tok/s (+11.5%)** | **670.2** | **424.9** | **294.6 (+21.6%)** | 275.7 | 523.2 (+26.4%) | **607 / 1,874 / 3,903** | **LIVE CHAMPION** |
| **`Exp2B`** | NVFP4 / `flashinfer_cutlass` W4A4 | GPU VRAM | FlashInfer / BF16 | BF16 (791K) / FP8 | `incoai` | 10.66 ms (`93.8 Hz`) | 396.5 tok/s (+5.3%) | 602.6 | 418.6 | 239.8 | 248.9 | 481.7 | 586 / **2,010** / 3,863 | Faster 15K TTFT (-15%), slower decode |
| **`Exp2C`** | NVFP4 / `marlin` W4A16 | GPU VRAM | FlashInfer / BF16 | BF16 (792K) / FP8 | `RadixArk` | 10.0 ms (`100 Hz`) | 419.2 tok/s (+11.3%) | 665.3 | 394.1 | 253.9 | **283.4** | **550.5** | — | Tied overall; `incoai` wins coding & ZH T=1.0 |
| **`Exp2D`** | NVFP4 / `marlin` W4A16 | GPU VRAM | FlashInfer / BF16 | `fp8_e4m3` (1.31M) / FP8 | `incoai` | — | CRASH | — | — | — | — | — | — | Incompatible w/ SM120 QSA decode |

---

## 3. Key Findings & Takeaways

1. **Marlin W4A16 + GPU PLE + FlashInfer GDN breaks the 10 ms/step barrier (`9.97 ms/step = 100.3 steps/s`)**:
   - Cuts single-stream DFlash2 step latency by **-19.0%** vs. FP8 Lossless (`12.3 ms → 9.97 ms`), lifting math to **670.2 tok/s**, 15.3K warm-context decode to **523.2 tok/s (+26.4%)**, and Chinese creative reasoning (`T=1.0`, `dsh` default) from **242.3 → 294.6 tok/s (+21.6%)**.
   - Simultaneously nearly doubles `C=32` throughput (`~2,100 → 3,902.5 tok/s` at `130.5 ms` TTFT).
2. **`marlin` (W4A16) beats `flashinfer_cutlass` (W4A4) on both speed and precision for SM120 DFlash2**:
   - At DFlash2 `block_size=8`, routed MoE active batch size per expert is tiny (`M ≈ 1–3`), where W4A4 dynamic activation quantization + CUTLASS epilogue overhead outweighs 4-bit MMA savings. Marlin's fused W4A16 dequant-GEMM keeps activations in exact BF16 and runs **6.9% faster per step** (`9.97` vs `10.66 ms/step`).
3. **Why `Exp1` OOM'd and `Exp2D` crashed**:
   - `--mem-fraction-static 0.88` left only `0.50 GiB` free VRAM after CUDA graph capture, causing 15K prefill to OOM in `_breakable_ple_forward`. Lowering to `--mem-fraction-static 0.85` (with GPU PLE) keeps `~5.9 GiB` free headroom while still holding **792,448 BF16 KV tokens**.
   - `--kv-cache-dtype fp8_e4m3` crashes at decode time under SM120 `trtllm-gen` QSA sparse decode; `bf16` KV cache is both rock-solid and preserves full long-context precision.
4. **Accuracy Verification (`Exp2A` vs `FP8-Lossless`)**:
   - `math_t0`: Both produce exact `FINAL: 42373.36` with clean intermediate verification steps.
   - `longctx_cold` (15,260-token telemetry haystack): Both recall **3/3 exact values** (`secret_checksum=948271`, `temp_c=54`, `bw_gbs=1662`) and identify `err_code=3` correctly.
   - `longctx_warm`: Exact arithmetic `54 × 1662 = 89,748` verified.

---

## 4. Concurrency Scaling Sweep (`C=1 → 96`) & Capacity Ceilings

Measured directly on `pro6000` VM localhost against the live NVFP4 Marlin W4A16 champion (`results/nvfp4_concurrency_sweep_c1_c96.json`, `max_tokens=256`, `T=0.0`):

| Concurrency `C` | System Throughput | Per-Req Decode | Avg TTFT | P95 TTFT | Errors | Execution Regime |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 556.3 tok/s | **600.5 tok/s** | 33.6 ms | 33.6 ms | 0 | Full CUDA Graph |
| 8 | 1,903.5 tok/s | **291.1 tok/s** | 42.5 ms | 42.6 ms | 0 | Multi-agent sweet spot |
| 16 | 2,840.2 tok/s | **218.0 tok/s** | 69.7 ms | 70.7 ms | 0 | Full CUDA Graph |
| **32** | **3,814.7 tok/s** | **139.1 tok/s** | **113.8 ms** | **116.4 ms** | **0** | **Peak throughput (full `--cuda-graph-max-bs-decode 32`)** |
| 48 | 2,581.6 tok/s | 112.6 tok/s | 1,389.0 ms | 3,427.5 ms | 0 | Exceeds `CG=32` → eager dispatch cliff (`max_running_requests` capped at `42` by `max_mamba_cache_size=211`) |
| 64 | 3,432.4 tok/s | 116.4 tok/s | 1,089.6 ms | 2,928.9 ms | 0 | 42 in-flight + 22 queued cleanly |
| 96 | 3,371.9 tok/s | 103.9 tok/s | 2,192.4 ms | 5,526.2 ms | 0 | 42 in-flight + 54 queued cleanly |

**Capacity rules**:
- **Optimal operating ceiling**: **`C ≤ 32`** (stays inside full CUDA Graphs; `33..42` drops into eager mode).
- **Hard in-flight cap**: **`42` active sequences** (`max_mamba_cache_size=211` ÷ 5 state slots/req); higher concurrency queues cleanly with `0` errors.
- **KV cache capacity (`792,448` BF16 tokens)**: supports full `C=32` up to `16K` independent context per request (`~24` @ `32K`, `~12` @ `64K`, or full `32` with shared Radix prefix).

---

## 5. Production Deployment & One-Click Switching

- **Live default launcher**: [`configs/start_sglang_nvfp4_dflash2.sh`](../configs/start_sglang_nvfp4_dflash2.sh) (listens on `0.0.0.0:8000`, exposes `--served-model-name qwen4-35b-a3b-fp8-abliterated`, enables `--enable-cache-report` for `dsh` / `Agent Speed`).
- **One-click switching on Colab**:
  ```bash
  bash /content/switch_backend.sh sglang-nvfp4     # Max-speed NVFP4 Marlin W4A16 + GPU PLE + DFlash2 (LIVE)
  bash /content/switch_backend.sh sglang-lossless  # Strictly lossless FP8-Abliterated + DFlash2
  bash /content/switch_backend.sh vllm-balanced    # High-concurrency vLLM (C=64..304, up to 9.6K steady)
  ```
