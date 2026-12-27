# Qwen4-35B-A3B-FP8 Performance Optimization on NVIDIA RTX PRO 6000 Blackwell (96 GB, SM120)

Systematic Roofline modeling, Nsight Systems (`nsys`) kernel profiling, vLLM & SGLang source-code auditing, SM120 Triton 3.8.0 MoE autotuning, and **48 controlled experiments** (`30` vLLM + `13` SGLang FP8/DFlash2 + `5` SGLang NVFP4/DFlash2) optimizing `Qwen4-35B-A3B` on a single **NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB GDDR7, 188 SMs, SM120)**.

## Key Results Summary

| Engine / Profile | Precision Contract | `C=1` Sustained / Peak | `C=1` Step / TTFT | `C=96` / `C=256` Agg | Peak Wall / Steady-State | Quality |
|---|---|---:|---:|---:|---:|---|
| **vLLM Baseline (`exp00`)** | FP8 + NVFP4 KV + FP32 SSM + MTP `k=3` | 242.6 (271.3) tok/s | 11.16 ms / 31.6 ms | 3,827 / 3,958 | 3,958 / 4,772 | Baseline |
| **vLLM Strict FP32-SSM (`exp08a`)** | FP8 + NVFP4 KV + FP32 SSM + MTP `k=3` | 282.8 (305.0) tok/s | 9.64 ms / **24.0 ms** | 4,317 / 4,481 | 4,481 / ~5,200 | **4/4 PASS** |
| **vLLM Balanced (`exp10b`)** | FP8 + NVFP4 KV + FP16 SSM + MTP `k=2` | 276.7 (290.2) tok/s | 8.41 ms / 26.1 ms | **5,406** / 7,954 | 8,196 / **9,653** (`C=304`) | **4/4 PASS** |
| **vLLM Max C=256 (`exp10a`)** | FP8 + NVFP4 KV + FP16 SSM + MTP `k=2` | 266.8 (284.1) tok/s | 8.38 ms / 26.9 ms | 5,361 / **8,100** | 8,355 / 9,629 (`C=304`) | **4/4 PASS** |
| **vLLM Pure-Text 10K (`exp10d`)** | FP8 + NVFP4 KV + FP16 SSM + MTP `k=1` | 254.2 (260.9) tok/s | **7.03 ms** / 24.3 ms | — / 7,973 | **9,251** / **10,813** (`C=448`) | Text-Only |
| **SGLang + DFlash2 FP8 Lossless (`sgl12`)** | **Strict Lossless: FP8 + BF16 KV (1.22M) + FP32 SSM + DFlash2 Block-8** | **519.5 tok/s GSM8K / 596.7 Math / 333–415 Code** | 11.60–12.3 ms / 30.5 ms | `C=16`: 1,230 | 91K Radix Hit: **399 ms TTFT, 359 tok/s** | **4/4 PASS** |
| **SGLang + DFlash2 NVFP4 (`Exp2A`, PRO 6000 LIVE)** | **Experts-only NVFP4 × BF16 Act (Marlin W4A16) + GPU PLE + BF16 KV (792K) + BF16 SSM** | **670.2 tok/s Math / 523.2 @ 15K Ctx / 294.6 ZH Creative** | **9.97 ms (`100.3 Hz`)** / 35.7 ms | `C=8`: 1,874 / `C=32`: **3,903** | **+11.5% avg, +21.6% ZH creative, +26.4% 15K ctx** | **PASS (Exact Math & 15K NIAH)** |
| **B300 SXM6 FP8 Lossless (`B5`, SM103)** | **Strict Lossless FP8 + GPU PLE + `flashinfer_trtllm` + BF16 KV (4.36M) + DFlash2** | **1,253.5 Math / 883.1 Code / 944.2 @ 15K Ctx (790.0 mean)** | **5.52 ms (`181 Hz`)** / 50 ms | `C=32`: **5,056** / `C=64`: **7,126** | **`C=128`: 9,156 wall / 10,790 srv peak (`295 ms` TTFT)** | **PASS (Exact Math & 15K NIAH)** |
| **B300 SXM6 NVFP4 Champ (`A9`, SM103)** | **NVFP4 + `flashinfer_cutedsl` + GPU PLE + FI-GDN BF16 + BF16 KV (4.81M) + DFlash2** | **1,464.6 Math / 1,070.8 Code / 927.7 @ 15K Ctx (894.0 mean)** | **4.90 ms (`204 Hz`)** / 48 ms | `C=32`: **5,761** / `C=64`: **8,008** | **`C=128`: 10,430 wall / 11,533–12,565 srv peak (`246 ms` TTFT)** | **PASS (Exact Math & 15K NIAH)** |

- **Strictly Lossless Single-Stream Decode (`C=1`, SGLang `main` + `incoai/Qwen4-35B-A3B-DFlash2`)**: Breaks **500+ tok/s** with **zero precision degradation** (exact original FP8 weights, 100% unquantized BF16 KV cache + BF16 Indexer holding `1,217,664` tokens, exact FP32 GDN SSM via SGLang's lossless `(u, k, g)` tuple ring, and exact lossless block verification `arXiv:2403.10444 Algorithm 2`): **`519.5 tok/s`** sustained on GSM8K math, **`557.4 tok/s`** sustained decode peak (`AL=6.62`), **`333.1 tok/s`** on 1,536-token Python coding, and **`359.1 tok/s`** at **91,113-token context** (`399 ms` Radix prefix-hit TTFT).
- **High-Concurrency Throughput (vLLM `C=256..448`)**: **`8,099.9 tok/s`** at `C=256` (`+104.6%` vs standardized baseline, `2.54×` vs prior `3,191.5 tok/s` peak) with `C=256` TTFT reduced **`6.9×`** (`8.44 s → 1.23 s`); pure-text `k=1` reaches **`9,250.9 tok/s` wall-time** and **`10,812.6 tok/s` steady-state** at `C=448`.

## Root Causes Discovered & Fixed

1. **vLLM SM120 MoE Backend Selection (`DeepGEMM` → `Humming` W8A16 / `Triton` W8A8)**: vLLM `oracle/fp8.py` lacked an SM120 preference rule despite shipping a tuned RTX PRO 6000 Blackwell Triton config (`E=256,N=512`). Replacing DeepGEMM cut `C=1` MoE time by **-35.0%** (`4.14 → 2.69 ms/step`) and `C=64` MoE time by **-22.7%**.
2. **vLLM GDN FP32 SSM State 5× Write-Back Bottleneck (`--mamba-ssm-cache-dtype float16`)**: `nsys` revealed `gdn_decode_post_conv_mtp_kernel<float>` consumed **30.1% of `C=64` GPU time (`13.91 ms/step`)** writing `k+1` rollback snapshots and capping concurrency at **124 reqs**. Switching to `float16` accelerated GDN **2.13×** (`463.8 → 217.8 us/layer`), doubled KV concurrency, and passed **4/4 quality checks including 11,598-token NIAH recall**.
3. **vLLM MTP `k` Rebalancing & CUDA Graph Expansion**: Moving `k=3 → k=2` (or `k=1` for `C=448`) + raising `max_decode_cudagraph_capture_requests` from `128` to `320` unlocked zero-queueing single-wave execution up to `304–448` concurrent requests.
4. **SGLang + DFlash2 Strictly Lossless 500+ tok/s Optimization (`sgl00`–`sgl12`)**:
   - **SM120 Triton 3.8.0 MoE Autotuning** (`scripts/tune_sglang_sm120_moe.py`): Generated dedicated `99 KiB`-safe RTX PRO 6000 `up/gate` and `_down` configs (`M=1..4096`), eliminating SGLang's untuned fallback warning and lifting `C=4/16` by `+19–24%` and `C=1` peak from `445 → 518 tok/s`.
   - **`nsys` FlashInfer Draft `plan()` Bubble Elimination**: `nsys` exposed **`1.54 ms/step` of GPU idle gap** (`391 us/step` from two CPU FlashInfer `plan()` calls between verify and draft) while proving GPU compute was already at 90–100% GDDR7 Roofline (with PDL hiding `act_and_mul` and `RMSNormGated`). Switching `--speculative-draft-attention-backend triton` + `--mamba-backend flashinfer` cut step time **`12.19 → 11.60 ms/step`**, lifting `math_reasoning` to `354.7 tok/s`, `cuda_kernel` `+30.5%`, and sustained `C=1` peak to **`557.4 tok/s`**.

## Repository Structure

- [`docs/PERFORMANCE_REPORT.md`](docs/PERFORMANCE_REPORT.md) — Full technical report (Roofline, vLLM & SGLang `nsys` kernel attribution, all 43 FP8 experiments, lossless verification, and frontier analysis)
- [`docs/NVFP4_VS_FP8_REPORT.md`](docs/NVFP4_VS_FP8_REPORT.md) — NVFP4 Marlin W4A16 + GPU-resident PLE + FlashInfer GDN vs. FP8 Lossless A/B speed & quality report (`9.97 ms/step`, `670 tok/s` math, `3,903 tok/s` `C=32`)
- [`docs/EVAL_BENCHMARK_REPORT.md`](docs/EVAL_BENCHMARK_REPORT.md) — Standard 8-benchmark Coding, Math, PhD Science & Multimodal Video scorecard (`1,459` evaluated items: HumanEval `96.34%`, MBPP `84.82%`, GSM8K `98.00%`, MATH-500 `98.00%`, AIME 2025 `80.00%`, AIME 2026 `73.33%`, GPQA Diamond `83.33%` / `90.16%` non-trunc, VideoIndex `51.92%` native)
- [`docs/B300_SM103_REPORT.md`](docs/B300_SM103_REPORT.md) — **NVIDIA B300 SXM6 AC (275 GB HBM3e, SM103)** transfer study & 13-experiment controlled ablation (`1,465 tok/s` math, `1,071 tok/s` coding, `10,430 tok/s` @ `C=128`, SM120 `marlin` → SM103 `flashinfer_cutedsl`/`flashinfer_trtllm` reversal, and Lossless FP8 + GPU PLE `9,156 tok/s` @ `C=128`)
- [`configs/`](configs/) — Ready-to-run production launch scripts (`start_sglang_dflash2_lossless.sh` LIVE + 4 vLLM profiles) + SM120-tuned SGLang Triton 3.8.0 MoE JSONs (`configs/sglang_triton_sm120/`)
- [`results/`](results/) — Complete benchmark JSONs (`exp00`–`exp10d`, `sgl00`–`sgl12`), `summary_experiments.csv`, `hw_microbench.json`, `roofline_analysis.json`, `nsys_baseline_analysis.json`, `nsys_champion_analysis.json`, `nsys_sglang_dflash2_c1.json`, and `*_quality.json`
- [`scripts/`](scripts/) — Reproducible vLLM & SGLang benchmark harnesses, SM120 Triton MoE autotuner, hardware microbenchmarks, Roofline calculator, `nsys` profiling scripts, and quality verifiers
