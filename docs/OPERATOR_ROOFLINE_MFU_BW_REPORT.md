# Per-Operator MFU & DRAM Bandwidth Utilization Analysis: RTX PRO 6000 (SM120) vs. NVIDIA B300 SXM6 AC (SM103)

This document quantifies **exact per-operator Model FLOPs Utilization (MFU%)** for compute-bound operators and **DRAM Bandwidth Utilization (% of theoretical bus peak and % of empirical STREAM)** for memory-bandwidth-bound operators on `Qwen4-35B-A3B` across both **NVIDIA RTX PRO 6000 Blackwell (SM120)** and **NVIDIA B300 SXM6 AC (SM103)**.

All figures come from:
1. Cold-L2-flushed single-operator microbenchmarks (`results/hw_microbench.json`, `results/b300/b300_ops_roofline.json`).
2. Live serving Nsight Systems (`nsys --cuda-graph-trace=node`) traces (`results/nsys_champion_analysis.json`, `results/nsys_sglang_dflash2_c1.json`, `results/b300/nsys_b300_a9_analysis.json`).

---

## 1. Hardware Baselines (Theoretical Spec vs. Measured Silicon Ceiling)

| Hardware Ceiling | RTX PRO 6000 (SM120, 600W) | NVIDIA B300 SXM6 AC (SM103, 1100W) | Notes |
|---|---:|---:|---|
| **DRAM Bus Spec** | **1,792.0 GB/s** (512-bit GDDR7 @ 28 Gbps) | **8,000.0 GB/s** (HBM3e) | Theoretical bus peak |
| **Empirical STREAM Add** | **1,486.4 GB/s** (**82.9%** of spec) | **6,968–7,027 GB/s** (**87.1–87.8%** of spec) | Achievable DRAM ceiling |
| **Dense BF16 TC Spec / Emp** | **500 TFLOPS** / **425.8 TFLOPS** (85.2%) | **2,250 TFLOPS** / **1,727.3 TFLOPS** (76.8%) | Without 2:4 sparsity (`8192³`) |
| **Dense FP8 TC Spec / Emp** | **1,000 TFLOPS** / **830.3 TFLOPS** (83.0%) | **4,500 TFLOPS** / **3,359.0 TFLOPS** (74.6%) | Without 2:4 sparsity (`8192³`) |
| **Dense NVFP4 TC Spec / Emp** | **2,000 TFLOPS** / — | **6,750 TFLOPS** / **5,186.7 TFLOPS** (76.8%) | B300 SM103 `16384³` CuTe-DSL (`1.54×` FP8) |
| **Ridge Point (BF16 / FP8 / FP4)** | `279 / 558 / 1,116` FLOP/B | `281 / 563 / 844` FLOP/B | Above Ridge → Compute-Bound |

---

## 2. Bandwidth-Bound Operators (Decode Phase: `C=1`, `C=32`, `C=64`, `C=128`)

Every Decode step of `Qwen4-35B-A3B` (except high-batch `lm_head` at `M ≥ 256`) is **DRAM-bandwidth-bound** or **kernel-latency-bound** (`AI = 1..60 FLOP/B << 281–844 FLOP/B`).

| Operator | Hardware & Serving Regime | Measured Kernel Time | Effective DRAM BW | **% of Theoretical Bus Spec** | **% of Empirical STREAM** | Diagnosis |
|---|---|---:|---:|---:|---:|---|
| **`lm_head` (`[M,2048]×[248320,2048]`, 1.02 GB)** | PRO 6000 `C=1` SGLang (`M=8`) | 674–680 µs | 1,496–1,509 GB/s | **83.5%–84.2%** | **~101%** | Fully saturated GDDR7 |
| **`lm_head` (CuTe-DSL Split-K PDL)** | B300 `C=1` SGLang `A9` (`M=8`) | **151.6 µs** (target) / 161.1 µs (draft) | **6,709** / 6,313 GB/s | **83.9%** / **78.9%** | **95.5%** / **89.8%** | Near-ideal HBM3e saturation |
| **Routed MoE (`E=256, top-8`, 40L)** | PRO 6000 `C=1` SGLang Triton FP8 (`M=8`) | 3.06 ms/step | ~1,515 GB/s | **84.5%** | **~102%** | Fully saturated GDDR7 |
| **Routed NVFP4 MoE (`flashinfer_cutedsl`, 40L)** | B300 `C=1` SGLang `A9` (`M=8`, 4.06 GB) | **1.037 ms/step** (`13.0 µs/GEMM`) | 3,920 GB/s | **49.0%** | **55.8%** | Short `13 µs` kernel: partial wave-tail / latency bound |
| **Routed NVFP4 MoE (`flashinfer_cutedsl`, 40L)** | B300 `C=32` (`M=256`) / `C=128` (`M=1024`) | 2.47 / 3.16 ms/step | **6,073–7,093 GB/s** | **75.9%–88.7%** | **86%–101%** | Fully saturated HBM3e (`MFU` only `3.1%–9.7%` of FP4) |
| **GDN SSM Decode (`30L, 32H×128×128`)** | PRO 6000 `C=64` vLLM FP16 (`5×` state, 10.1 GB) | 217.8 µs/L (`6.53 ms/step`) | **1,541 GB/s** | **86.0%** | **103.6%** | Fully saturated GDDR7 |
| **GDN SSM Decode (`30L, 32H×128×128`)** | PRO 6000 `C=64` vLLM FP32 (`5×` state, 20.1 GB) | 463.8 µs/L (`13.91 ms/step`) | **1,447 GB/s** | **80.8%** | **97.4%** | Fully saturated GDDR7 |
| **GDN BF16 Decode (`gdn_wide_vec`, `9×` state)** | B300 `C=1` (`9.4 MB/L`) | 7.6 µs/L (`0.23 ms/step`) | 1,242 GB/s | **15.5%** | **17.7%** | Launch-latency bound (`7.6 µs`) |
| **GDN BF16 Decode (`gdn_wide_vec`, `9×` state)** | B300 `C=32` (`302 MB/L`) / `C=128` (`1.21 GB/L`) | 68.7 / **226.2 µs/L** | 4,396 / **5,340 GB/s** | **54.9%** / **66.8%** | **62.6%** / **76.0%** | #1 kernel at `C=128` (`20.0%` GPU time, `36.2 GB/step`!) |
| **Small Dense BF16 Proj (`gdn_qkvz`, `qsa_qkv`)** | B300 `C=1` SGLang `A9` (`CuTe-DSL SplitK`) | 11.7 / 10.3 µs | **4,302** / 3,258 GB/s | **53.8%** / **40.7%** | **61.2%** / **46.4%** | Beats cuBLAS (`18.6 µs` / `34%`), still short-kernel bound |
| **Tiny Dense BF16 Proj (`attn_out`, `shared_mlp`)** | B300 `C=1..32` (`cold L2`) | 11.2–13.7 µs | 1,125–1,454 GB/s | **14.1%–18.2%** | **16.0%–20.7%** | Purely wave-tail & launch-latency bound on 148 SMs |

---

## 3. Compute-Bound Operators (High-Batch `lm_head` & `8K / 14.5K` Prefill)

Operators cross the Ridge Point (`~280 FLOP/B` BF16, `~844 FLOP/B` B300 NVFP4) only during **Prefill (`M=4096..8192`)** or **high-concurrency `lm_head` (`M ≥ 256`)**.

| Operator | Hardware & Regime | Measured Time | Achieved TFLOPS | **MFU vs. Theoretical Dense Spec** | **MFU vs. Empirical GEMM Peak** | Diagnosis |
|---|---|---:|---:|---:|---:|---|
| **`lm_head` (`M=256`, `AI=227`)** | PRO 6000 `C=64` vLLM (`nvjet_sm120`) | 812.6 µs | 320.4 TFLOPS | **64.1%** (of 500) | **75.3%** (of 425.8) | Crossing ridge point |
| **`lm_head` (`M=384`)** | PRO 6000 Microbench | 995.5 µs | 392.4 TFLOPS | **78.5%** (of 500) | **92.1%** (of 425.8) | Near-ceiling BF16 compute |
| **Dense BF16 `qsa_qkv` / `gdn_qkvz` (`M=384`)** | PRO 6000 Microbench | 41.9 / 54.9 µs | 370.4 / 352.2 TFLOPS | **74.1%** / **70.4%** | **87.0%** / **82.7%** | Compute-saturated |
| **`lm_head` (`M=256`, `AI=227`)** | B300 `C=32` Live `A9` | 195.5 µs | **1,331.9 TFLOPS** | **59.2%** (of 2,250) | **77.1%** (of 1,727) | Ridge-point transition |
| **`lm_head` (`M=1024`, `AI=681`)** | B300 `C=128` Live `A9` (`nvjet_sm103`) | **630.8 µs** | **1,651.1 TFLOPS** | **73.4%** (of 2,250) | **95.6%** (of 1,727) | **Compute-saturated BF16 ceiling!** |
| **Prefill Dense BF16 Projections (all 40L, `14.5K` tok)** | B300 Live `A9` (`chunk=8192`) | **40.95 ms** | **1,280.8 TFLOPS** | **56.9%** (of 2,250) | **74.2%** (of 1,727) | Aggregate across all small + large projections |
| **Prefill Large Dense BF16 (`qsa_qkv` / `shared_up` / `attn_out`, `M=8192`)** | B300 Microbench | 175 / 71 / 95 µs | **1,574 / 1,450 / 1,445 TFLOPS** | **69.9% / 64.4% / 64.2%** | **91.1% / 83.9% / 83.7%** | Near-ceiling BF16 MFU |
| **Prefill Routed NVFP4 MoE (`flashinfer_cutedsl`, `14.5K` tok)** | B300 Live `A9` (`chunk=8192`) | **17.13 ms** (19.31 ms all) | **1,704.5 TFLOPS** | **25.3%** (of 6,750) | **32.9%** (of 5,187) | Only `~256 tok/expert` (`AI≈280 < 844` FP4 ridge!) — transitional + grouped-GEMM tile overhead |
| **Prefill GDN Chunked (`CPDeltaRule`, 30L, `14.5K` tok)** | B300 Live `A9` (FlashInfer Blackwell) | **11.26 ms** | ~202.6 TFLOPS | **~9.0%** (of 2,250) | **~11.7%** | Inter-chunk sequential recurrence + small `D=128, C=64` |
| **Prefill QSA Sparse Attn (`_sparse_gqa_prefill`, 10L, `14.5K` tok)** | B300 Live `A9` (top-2048 sparse) | **48.17 ms** (**25.2%** of prefill!) | ~93.9 TFLOPS | **~4.2%** (of 2,250) | **~5.4%** | **#1 Prefill bottleneck**: Triton sparse-gather GQA overhead |

---

## 4. Two Newly Discovered B300 Optimization Opportunities (From Live `nsys`)

Our live `nsys` traces on B300 `A9` exposed two non-obvious bottlenecks for future kernel work:
1. **At `C=128` Decode (`33.3 ms/step`)**: **`gdn_wide_vec_kernel` (`20.0%`, `6.79 ms/step`, `9×` BF16 state writes = `36.2 GB/step`)** + **`_compact_kv` (`19.3%`, `6.54 ms/step`)** + **`_fused_mamba_state_scatter` (`6.8%`, `2.31 ms/step`)** together consume **46.1% of the entire B300** — more than all 40 layers of NVFP4 MoE (`15.4%`) and Dense BF16 GEMMs (`17.4%`) combined! Enabling SGLang's lossless `(u, k, g)` tuple ring (instead of `8×` intermediate full SSM state materialization) for BF16 GDN + optimizing `_compact_kv` could unlock **15,000+ tok/s** on a single B300!
2. **At `14.5K` Cold Prefill (`183.9 ms` GPU busy)**: **`_sparse_gqa_prefill` + `_sparse_gqa_chunk_prefill`** take **`48.17 ms` (`25.2%`, only `~4.2%` MFU)** — replacing the Triton sparse GQA prefill kernel with a `tcgen05` / FlashMLA-style SM100 sparse attention kernel would immediately cut 15K TTFT by ~20–25%.
