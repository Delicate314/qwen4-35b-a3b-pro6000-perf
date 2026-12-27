# Qwen4-35B-A3B Optimization Transfer Study: RTX PRO 6000 (SM120) → NVIDIA B300 SXM6 AC (SM103)

This report evaluates whether the **SGLang `main` + DFlash2 + GPU-Resident PLE + FlashInfer GDN BF16 + NVFP4** optimization stack developed on **NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7, SM120)** transfers to a single **NVIDIA B300 SXM6 AC (275 GB HBM3e, SM103 / Blackwell Ultra)** (`b300-1`, GPU 0, Driver `595.91.07` / CUDA `13.2`), isolates each optimization's gain via controlled ablations, and establishes the optimal **SM103-native** recipes for both **NVFP4** and **Strictly Lossless FP8**.

> **TL;DR Verdict**: **Yes — the core optimization pillars deliver an even larger speedup on B300 (`2.72×` NVFP4, `2.92×` Lossless FP8 at `C=1`; up to `10,430 tok/s` wall / `12,565 tok/s` server peak at `C=128`)**, **BUT** porting the SM120 config verbatim leaves **19–30%+** performance on the table (and hits a `C=64` cliff). Three architecture-specific adjustments are mandatory on SM103:
> 1. **Do NOT use `--moe-runner-backend marlin` on B300**: SM120's W4A16 champion (`marlin`, `751 tok/s`) is **16–23% slower** than B300's native `tcgen05` FP4 MoE backends (**`flashinfer_cutedsl` `894 tok/s` / `10,430 @ C=128`** and **`flashinfer_trtllm` `878–897 tok/s` / `10,130 @ C=128`**) — and even slower than B300 Lossless FP8 (`790 tok/s`)!
> 2. **Unlock `--cuda-graph-max-bs-decode 128 --max-running-requests 128`**: Keeping PRO 6000's `CG=32` triggers a `4.7×` eager cliff at `C=64`, while omitting `--max-running-requests 128` caps SGLang at its default `48` (`6,609 tok/s` ceiling vs `10,430 tok/s` unlocked).
> 3. **On B300 (275 GB HBM3e, 7.03 TB/s), Strictly Lossless FP8 + GPU PLE closes the gap to within 11.6% of NVFP4** (`790.0` vs `894.0 tok/s` mean, `9,156` vs `10,430 tok/s` @ `C=128`, with **4.36M BF16 KV tokens** free).

---

## 1. Hardware Microbenchmark & Roofline Shift (SM120 vs. SM103)

Measured with [`scripts/hw_microbench.py`](../scripts/hw_microbench.py) on `b300-1` GPU 0 (`results/b300/hw_microbench_b300.json`) vs. RTX PRO 6000 (`results/hw_microbench.json`):

| Hardware Metric | RTX PRO 6000 (SM120) | NVIDIA B300 SXM6 AC (SM103) | Ratio (B300 / PRO 6000) |
|---|---:|---:|---:|
| VRAM Capacity | 101.97 GB GDDR7 | **287.42 GB HBM3e** (275,040 MiB) | **2.82×** |
| SMs / L2 Cache | 188 SMs / 128 MB | 148 SMs / 126.5 MB | 0.79× SMs (higher IPC + `tcgen05`) |
| Measured DRAM BW (2 GiB STREAM Add) | 1,486.4 GB/s | **7,027.1 GB/s** | **4.73×** |
| Measured `lm_head` BF16 GEMM (`M=1` / `M=128`) | 674.6 µs / 735.0 µs | **150.6 µs / 172.8 µs** (`6,758 GB/s`) | **4.48× / 4.25×** |
| Small Projection `gdn_qkvz` (`M=1` / `M=128`) | 10.3 µs / 25.3 µs | **11.9 µs / 11.2 µs** | **0.87× (`M=1`) / 2.27× (`M=128`)** |
| Small Projection `attn_out` (`M=1` / `M=384`) | 8.2 µs / 28.4 µs | **14.3 µs / 11.1 µs** | **0.57× (`M=1`) / 2.56× (`M=384`)** |
| Peak GEMM `8192³` (BF16 / FP8) | 425.8 / 830.3 TFLOPS | **1,745.4 / 3,117.8 TFLOPS** | **4.10× / 3.76×** |
| PCIe H2D / D2H | 56.9 / 56.6 GB/s | 55.6 / 57.3 GB/s | 1.00× |

### Roofline Consequence (`scripts/roofline_b300_vs_pro6000.py`)

For a single-stream (`C=1`) DFlash2 (`block_size=8`) decode step (`~12.7 GB` FP8 / `~9.5 GB` NVFP4):
- On **PRO 6000 (`1.49 TB/s`)**, DRAM traffic alone takes **`8.55 ms` (FP8)** / **`6.42 ms` (NVFP4)** — strongly **memory-bandwidth bound** (`12.3 ms` / `9.97 ms` measured).
- On **B300 (`7.03 TB/s`)**, DRAM traffic collapses to **`1.81 ms` (FP8)** / **`1.36 ms` (NVFP4)** — a mere **`0.45 ms`** DRAM delta! Measured step latency is **`5.52 ms` (FP8)** / **`4.85 ms` (NVFP4)**, proving `C=1` on B300 is **~72% dominated by the `~3.5 ms` fixed kernel-launch / small-GEMM / draft latency floor** (which matches `hw_microbench_b300.json`'s flat `11–14 µs` small-GEMM floor from `M=1..128`!).
- **Why DFlash2 + High Concurrency explode on B300**: Verifying 8 draft tokens (`M=8`) or batching up to `M=128` stays almost flat on the kernel latency floor while multiplying emitted tokens per step.

---

## 2. Controlled Ablation & SM103 Backend Shootout (13 Experiments, Single B300 GPU)

All runs executed on `b300-1` (`CUDA_VISIBLE_DEVICES=0`, isolated `sglang main` + `torch 2.16` + `flashinfer 0.7.8` + `nvidia-cutlass-dsl 4.9.0` + `tilelang 0.1.16`) via [`scripts/run_b300_matrix.py`](../scripts/run_b300_matrix.py) and [`scripts/bench_b300_suite.py`](../scripts/bench_b300_suite.py) (exact same 6-task suite as PRO 6000 + concurrency sweep).

### Track A — NVFP4 (`RadixArk/Qwen4-35B-A3B-NVFP4`)

| Exp | Config Delta | MoE Backend | `C=1` Step | 6-Task Mean Decode | Mean E2E | `math_t0` | `code_t0` | `pelican_zh` (`T=0/1`) | `longctx_warm` (15.3K) | `C=1` req | `C=32` sys | `C=64` sys | `C=128` sys | Peak Srv Gen |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A0`** | AR Baseline (No DFlash2, CPU PLE, Triton GDN FP32) | `auto` (`trtllm`) | ~3.0 ms | 328.5 | 270.4 | 332.5 | 331.6 | 333.5 / 330.5 | 322.9 | 335.3 | 4,439 | — | — | 5,150 |
| **`A1`** | + **DFlash2 (`block_size=8`)** | `auto` (`trtllm`) | 5.12 ms | **813.5 (+148%)** | 709.2 | 1,338.9 | 830.5 | 536.9 / 563.8 | 932.6 | 571.1 | 5,395 | — | — | 6,364 |
| **`A2`** | + **GPU PLE (`--no-ple-offload-embedding`)** | `auto` (`trtllm`) | 5.11 ms | **840.4 (+156%)** | 725.5 | 1,336.1 | 823.1 | 536.6 / 748.5 | 860.7 | 616.5 | 5,350 | — | — | 6,566 |
| **`A3`** | **Exact PRO 6000 Champ** (`marlin` + GPU PLE + FI-GDN + `CG=32`) | **`marlin` (W4A16)** | 5.69 ms | **751.3 (-11% vs A2!)** | 427.2* | 1,222.4 | 711.1 | 509.0 / 488.6 | 935.8 | 523.1 | 4,453 | 1,258 (cliff) | — | 5,867 |
| **`A5`** | B300 + GPU PLE + FI-GDN BF16 + `CG=32` | `flashinfer_cutlass` | 5.94 ms | 756.3 | 655.1 | 1,210.0 | 749.1 | 529.7 / 616.1 | 823.3 | 487.9 | 4,993 | 1,549 (cliff) | — | 7,952 |
| **`A4`** | B300 + GPU PLE + FI-GDN BF16 + `CG=32` | `flashinfer_trtllm` | **4.85 ms** | 879.1 | 766.7 | 1,411.4 | 1,038.5 | 595.5 / 574.5 | 902.5 | **719.3** | **5,785** | 1,485 (cliff) | — | 7,329 |
| **`A6`** | B300 + GPU PLE + FI-GDN BF16 + `CG=32` | `flashinfer_cutedsl` | 4.88 ms | 880.6 | 761.6 | 1,428.7 | **1,074.2** | **608.7** / 548.6 | 879.1 | 603.2 | 5,673 | 1,217 (cliff) | — | 7,143 |
| **`A7`** | B300 `CG=128` (default `max_running_requests=48`) | `auto` (`trtllm`) | 4.87 ms | **897.3** | **781.4** | 1,409.7 | 1,037.9 | 594.9 / 541.0 | **1,022.4** | 567.6 | 5,721 | 5,861 | 6,609 (cap=48) | 9,961 |
| **`A8`** | **B300 `CG=128` + `max_running_requests=128`** | `flashinfer_trtllm` | 4.87 ms | 878.3 | 765.9 | 1,414.7 | 1,040.8 | 597.1 / 525.4 | 900.3 | 693.8 | 5,738 | 7,867 | 10,130 (`258ms`) | **12,565** |
| **`A9`** | **B300 CHAMPION (`CG=128` + `max_running_requests=128`)** | **`flashinfer_cutedsl`** | 4.90 ms | **894.0 (+172%)** | **773.4** | **1,464.6** | **1,070.8** | **601.0 / 588.8** | 927.7 | 712.7 | 5,761 | **8,008** | **10,430 (`246ms`)** | 11,533 |

*\*`A3` E2E included first-ever cold JIT compile latency on `T=1.0` sampling and long-context TileLang QSA kernels.*

### Track B — Strictly Lossless FP8 (`slugger2333/Qwen4-35B-A3B-FP8-Abliterated`)

| Exp | Config | MoE Backend | `C=1` Step | 6-Task Mean Decode | Mean E2E | `math_t0` | `code_t0` | `longctx_warm` (15.3K) | `C=1` req | `C=32` sys | `C=64` sys | `C=128` sys | Peak Srv Gen |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B0`** | FP8 AR Baseline (No DFlash2, CPU PLE, Triton GDN FP32) | `triton` | ~3.7 ms | 270.1 | 256.6 | 273.3 | 273.0 | 264.9 | 274.4 | 3,915 | — | — | 4,668 |
| **`B1`** | **Exact PRO 6000 `sgl12` Lossless** (DFlash2 + CPU PLE + Triton MoE) | `triton` | 5.82 ms | **726.7 (+169%)** | 639.0 | 1,215.2 | 677.6 | 856.3 | 537.2 | 4,693 | — | — | 5,323 |
| **`B5`** | **B300 LOSSLESS FP8 CHAMPION** (GPU PLE + FI-GDN BF16 + `CG=128` + `mr=128`) | **`flashinfer_trtllm`** | **5.52 ms** | **790.0 (+192% / 2.92×)** | **694.6** | **1,253.5** | **883.1** | **944.2** | **597.2** | **5,056** | **7,126** | **9,156 (`295ms`)** | **10,790** |

---

## 3. Cross-GPU Headline Comparison: RTX PRO 6000 (SM120) vs. NVIDIA B300 (SM103)

| Workload / Metric | PRO 6000 FP8 Lossless (`sgl12`) | PRO 6000 NVFP4 Champ (`Exp2A`) | B300 FP8 Lossless Champ (`B5`) | B300 NVFP4 Champ (`A9`) | B300 NVFP4 vs PRO 6000 NVFP4 |
|---|---:|---:|---:|---:|---:|
| Winning MoE Backend | `triton` W8A8 | `marlin` W4A16 | `flashinfer_trtllm` | **`flashinfer_cutedsl`** | SM103 native `tcgen05` |
| `C=1` DFlash2 Step Latency | 12.3 ms (81 Hz) | 9.97 ms (100 Hz) | **5.52 ms (181 Hz)** | **4.90 ms (204 Hz)** | **2.03× faster** |
| 6-Task Mean Decode (`C=1`) | 376.6 tok/s | 419.8 tok/s | **790.0 tok/s** | **894.0 tok/s** | **2.13×** |
| `math_t0` Decode (`C=1`) | 596.7 tok/s | 670.2 tok/s | **1,253.5 tok/s** | **1,464.6 tok/s** | **2.19×** |
| `code_t0` Decode (`C=1`) | 415.5 tok/s | 424.9 tok/s | **883.1 tok/s** | **1,070.8 tok/s** | **2.52×** |
| `longctx_cold` 15.3K TTFT (Cold Prefill) | ~1,000 ms (VM) | ~900 ms (VM) | **314.0 ms (48.6K tok/s)** | **291.3 ms (52.4K tok/s)** | **~3.1×** |
| `longctx_warm` 15.3K Decode | 413.9 tok/s | 523.2 tok/s | **944.2 tok/s (`84ms`)** | **927.7–1,022.4 tok/s (`86ms`)** | **1.77–1.95×** |
| BF16 KV Cache Capacity (GPU PLE on) | 1.22M (CPU PLE) | 792K tok | **4.36M tok** | **4.81M–5.63M tok** | **6.1–7.1×** |
| Mamba Cache Capacity (`max_mamba_cache_size`) | ~211 | 211 (cap 42 req) | **991 (cap ~240 req)** | **1,069 (cap ~260 req)** | **5.1×** |
| `C=32` Wall Aggregate Throughput | ~2,100 tok/s | 3,815–3,903 tok/s | **5,056 tok/s (`136ms`)** | **5,761 tok/s (`148ms`)** | **1.51×** |
| Peak Wall Aggregate Throughput (`C=max`) | — | 3,815 tok/s (`C=32`) | **9,156 tok/s (`C=128`, `295ms`)** | **10,430 tok/s (`C=128`, `246ms`)** | **2.73×** (still scaling!) |
| Server Peak Gen Throughput | — | — | **10,790 tok/s** | **11,533–12,565 tok/s** | Only 1% KV / 52% Mamba used |

---

## 4. Production Launchers (Ready for B300)

- **Max-Speed NVFP4 on B300**: [`configs/start_sglang_b300_nvfp4_dflash2.sh`](../configs/start_sglang_b300_nvfp4_dflash2.sh) (`MOE_BACKEND=flashinfer_cutedsl` by default, or `MOE_BACKEND=flashinfer_trtllm` for faster cold boot with zero CuTe-DSL JIT wait).
- **Strictly Lossless FP8 on B300**: [`configs/start_sglang_b300_fp8_lossless_dflash2.sh`](../configs/start_sglang_b300_fp8_lossless_dflash2.sh) — zero quantization loss, GPU-resident 20B PLE, `790 tok/s` mean decode (`1,254 tok/s` math), `9,156 tok/s` @ `C=128`, **4.36M BF16 KV tokens**.
