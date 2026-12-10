# Qwen4-35B-A3B-FP8 Performance Optimization on NVIDIA RTX PRO 6000 Blackwell (96 GB, SM120)

Systematic Roofline modeling, Nsight Systems (`nsys`) kernel profiling, vLLM source-code auditing, and 30 controlled experiments optimizing `Qwen4-35B-A3B-FP8-Abliterated` (vLLM `0.35.0rc1`) on a single **NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB GDDR7, 188 SMs, SM120)**.

## Key Results Summary

| Profile / Experiment | `C=1` Avg (Peak) | `C=1` Step / TTFT | `C=96` Agg | `C=128` Agg | `C=256` Agg (TTFT avg) | Peak Wall-Time | Peak Steady-State | Quality |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline (`exp00_baseline`)** | 242.6 (271.3) tok/s | 11.164 ms / 31.6 ms | 3,826.5 | 3,720.5 | 3,958.4 (8.44 s) | 3,958.4 (`C=256`) | 4,772.4 (`124 req`) | Baseline |
| **Strict FP32-SSM Latency (`exp08a`)** | **282.8 (305.0) tok/s** | 9.639 ms / **24.0 ms** | 4,316.8 | 4,210.2 | 4,480.5 (7.46 s) | 4,480.5 (`C=256`) | ~5,200 | **4/4 PASS** |
| **Production Balanced (`exp10b`, Deployed)** | **276.7 (290.2) tok/s** | **8.405 ms** / 26.1 ms | **5,405.6** | 6,210.1 | 7,953.8 (1.30 s) | 8,196.4 (`C=304`) | **9,653.0** (`304 req`) | **4/4 PASS** |
| **Multimodal Max C=256 (`exp10a`)** | 266.8 (284.1) tok/s | **8.377 ms** / 26.9 ms | 5,360.6 | **6,266.1** | **8,099.9 (1.23 s)** | **8,354.5** (`C=304`) | 9,628.5 (`304 req`) | **4/4 PASS** |
| **Pure-Text 10K Ceiling (`exp10d`)** | 254.2 (260.9) tok/s | **7.033 ms** / 24.3 ms | — | 6,137.4 | 7,972.7 (1.27 s) | **9,250.9** (`C=448`) | **10,812.6** (`448 req`) | Text-Only |

- **Single-Stream Decode (`C=1`)**: Up to **`282.8 tok/s` avg / `305.0 tok/s` peak** (`+16.6%` vs standardized baseline, **`+48.4%`** vs prior `190.6 tok/s`), TTFT down **`-24.3%`** (`31.6 → 24.0 ms`).
- **Multi-Concurrency Throughput (`C=256..448`)**: **`8,099.9 tok/s`** at `C=256` (`+104.6%` vs standardized baseline, **`2.54×`** vs prior `3,191.5 tok/s` peak) with `C=256` TTFT reduced **`6.9×`** (`8.44 s → 1.23 s`); pure-text `k=1` reaches **`9,250.9 tok/s` wall-time** and **`10,812.6 tok/s` steady-state** at `C=448`.

## Root Causes Discovered & Fixed

1. **SM120 MoE Backend Selection (`DeepGEMM` → `Humming` W8A16 / `Triton` W8A8)**: vLLM `oracle/fp8.py` lacked an SM120 preference rule despite shipping a tuned RTX PRO 6000 Blackwell Triton config (`E=256,N=512`). Replacing DeepGEMM cut `C=1` MoE time by **-35.0%** (`4.14 → 2.69 ms/step`) and `C=64` MoE time by **-22.7%**.
2. **GDN FP32 SSM State 5× Write-Back Bottleneck (`--mamba-ssm-cache-dtype float16`)**: `nsys` revealed `gdn_decode_post_conv_mtp_kernel<float>` consumed **30.1% of `C=64` GPU time (`13.91 ms/step`)** writing `k+1` speculative rollback snapshots and capping concurrency at **124 reqs**. Switching to `float16` (`gdn_decode_16bit_kernel<__half>`) accelerated GDN **2.13×** (`463.8 → 217.8 us/layer`), doubled KV concurrency, and passed **4/4 quality checks including 11,598-token NIAH recall**.
3. **MTP `k` Rebalancing & CUDA Graph Expansion**: Moving `k=3 → k=2` (or `k=1` for `C=448`) + raising `max_decode_cudagraph_capture_requests` from `128` to `320` unlocked zero-queueing single-wave execution up to `304–448` concurrent requests.

## Repository Structure

- [`docs/PERFORMANCE_REPORT.md`](docs/PERFORMANCE_REPORT.md) — Full technical report (Roofline, `nsys` before/after kernel attribution, all 30 experiments, quality verification, SGLang/DFlash2 + NVFP4/`b12x` frontier analysis)
- [`configs/`](configs/) — Ready-to-run production launch scripts for all 4 operating regimes
- [`results/`](results/) — Complete benchmark JSONs (`exp00`–`exp10d`), `summary_experiments.csv`, `hw_microbench.json`, `roofline_analysis.json`, `nsys_baseline_analysis.json`, `nsys_champion_analysis.json`, and `*_quality.json`
- [`scripts/`](scripts/) — Reproducible benchmark harness, hardware microbenchmarks, Roofline calculator, `nsys` profiling & SQLite analysis scripts, ablation batch runners, and quality verifier
