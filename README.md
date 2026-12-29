# Qwen4-35B-A3B Inference Performance & Kernel Optimization (Blackwell SM103 / SM120)

High-performance single-GPU inference optimization, custom Blackwell kernel patches, Roofline/Nsight (`nsys`) profiling, and standardized evaluation for **`Qwen4-35B-A3B`** (`NVFP4` & strict lossless `FP8`) across **NVIDIA B300 SXM6 AC (275 GB HBM3e, SM103)** and **NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7, SM120)**.

Benchmark methodology, Pareto curves, steady-state step metrics (`avg_SPS` / `max_step`), deterministic `decode_ppl` regression fingerprints, and `Pass@1` evaluation tables are aligned with [deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer).

Supported models & precision contracts:
- `RadixArk/Qwen4-35B-A3B-NVFP4` (experts-only NVFP4 + BF16 dense backbone + strict BF16 KV cache + `incoai/Qwen4-35B-A3B-DFlash2` block-8)
- `slugger2333/Qwen4-35B-A3B-FP8-Abliterated` (strict lossless FP8 + BF16 KV cache / vLLM FP8 MTP)

Supported hardware:
- **NVIDIA B300 SXM6 AC** (`SM103`, 275 GB HBM3e, 148 SMs, 8.0 TB/s spec / 7.03 TB/s STREAM)
- **NVIDIA RTX PRO 6000 Blackwell Server Edition** (`SM120`, 96 GB GDDR7, 188 SMs, 1.79 TB/s spec / 1.49 TB/s STREAM)

<details>
<summary>Key kernel & runtime optimizations</summary>

- **B300 Single-GPU Hybrid Dual-Path Fused NVFP4 MoE** ([`sglang_b300_hybrid_megamoe_opt.patch`](configs/patches/sglang_b300_hybrid_megamoe_opt.patch)): Keeps `w13_weight_noswap` (10.7 GB / 40L, zero-copy shared scales & `w2`, bit-exact `maxdiff=0.00000`), routing Decode (`M < 4096`) to AutoTuned `swap_ab=True` and Prefill (`M >= 4096`) to `swap_ab=False + FusedAct + FusedFinalize` (`14.5K` 40L MoE core `18.53 → 11.07 ms`, `39.1%` Spec / `50.9%` Emp NVFP4 MFU). Also includes Patch A enabling native `flashinfer_megamoe` (`MoEEpMegaLayer`) on Qwen4 for multi-GPU EP clusters.
- **Zero-Copy Blackwell TMA Bitmask Block-Sparse QSA Prefill & `_compact_kv` Early-Exit** ([`sglang_b300_qsa_opt.patch`](configs/patches/sglang_b300_qsa_opt.patch)): Cuts `14.5K` QSA prefill **`48.17 → 35.49 ms` (`-26.3%`)** and `C=128` `_compact_kv` **`6.54 → 1.19 ms/step` (`5.48×`)**, bit-exact on KV gather and BF16-exact (`maxdiff <= 0.0078`) on attention.
- **ReplaySSM Speculative Ring** (`--enable-linear-replayssm-spec --linear-attn-verify-backend triton`): Eliminates 9× BF16 GDN intermediate SSM writes + scatter (`9.10 → 3.98 ms/step` @ `C=128`, `-56.3%`) and frees `30.23 GB` VRAM, unlocking `C=256` CUDA-graphed serving.
- **SM120 Triton 3.8.0 MoE Autotuning & Draft `plan()` Bubble Elimination** (`PRO 6000`): Dedicated 99 KiB-safe SM120 MoE configs ([`configs/sglang_triton_sm120/`](configs/sglang_triton_sm120/)) + `--speculative-draft-attention-backend triton` + GPU-resident PLE (`--no-ple-offload-embedding`).

</details>

---

## Performance Benchmarks (Pareto Curves)

| Hardware | Prefill | Decode |
| :---: | :---: | :---: |
| **NVIDIA B300 (SM103, 1× GPU)** | [![B300 Prefill: non-cached input throughput vs. latency](docs/images/prefill_pareto_b300.png)](docs/images/prefill_pareto_b300.png) | [![B300 Decode: output throughput vs. interactivity](docs/images/decode_pareto_b300.png)](docs/images/decode_pareto_b300.png) |
| **RTX PRO 6000 (SM120, 1× GPU)** | [![PRO 6000 Prefill: non-cached input throughput vs. latency](docs/images/prefill_pareto_pro6000.png)](docs/images/prefill_pareto_pro6000.png) | [![PRO 6000 Decode: output throughput vs. interactivity](docs/images/decode_pareto_pro6000.png)](docs/images/decode_pareto_pro6000.png) |

All curves use real single-GPU measurements (`TP=1, EP=1`, strict BF16 KV cache on SGLang). Reproduce the B300 sweep and regenerate all four Pareto plots with:

```bash
# Run DeepInfer-aligned B300 prefill/decode steady-state sweep & PPL fingerprint
python scripts/bench_b300_deepinfer_aligned.py O8b_champion

# Regenerate all 4 Pareto PNGs (DeepInfer plot_pareto.py visual style)
uv run --with matplotlib python scripts/plot_pareto.py
```

---

## Steady-State Engine Metrics (DeepInfer `benchmark.py` Alignment)

### 1. B300 Non-Cached Prefill Sweep (Native `/generate`, `cached=0`, Zero HTTP Tokenizer Tax)

| `prefill_batch_size` (Non-cached Tokens) | `A9` Config + QSA TMA (`chunk=8K`, `swap_ab`) | **`O8b` Champion (`chunk=16K`, Hybrid `FusedAct+Fin`, `MIN=4096`) 🏆** | Gain (`O8b` vs `A9` cfg) |
|---:|---:|---:|---:|
| **2,048** | 38.32 ms (`53,440 tok/s/GPU`) | **36.13 ms (`56,682 tok/s/GPU`)** | `+6.1%` |
| **4,096** | 41.33 ms (`99,107 tok/s/GPU`) | **36.70 ms (`111,614 tok/s/GPU`)** | **`+12.6%`** |
| **8,192** | 81.99 ms (`99,918 tok/s/GPU`) | **74.31 ms (`110,243 tok/s/GPU`)** | **`+10.3%`** |
| **16,384** | 182.62 ms (`89,718 tok/s/GPU`) | **166.47 ms (`98,420 tok/s/GPU`)** *(unpatched `A9`: `83,207`, **`+18.3%`**)* | **`+9.7%`** |
| **32,768** | 390.59 ms (`83,893 tok/s/GPU`) | **353.47 ms (`92,704 tok/s/GPU`)** | **`+10.5%`** |

Raw JSONL records: [`results/b300/deepinfer_prefill_O8b_champion.jsonl`](results/b300/deepinfer_prefill_O8b_champion.jsonl), [`results/b300/deepinfer_prefill_A9_baseline.jsonl`](results/b300/deepinfer_prefill_A9_baseline.jsonl).

### 2. B300 & PRO 6000 Decode Steady-State Step Rate (`avg_SPS`, `max_step`) & Throughput Summary

| Platform / Profile | Precision & Spec Mode | `C=1` Speed (`tok/s/u`) | `C=1` Engine `avg_SPS` / `step` / `max_step` | `C=32` Wall (`tok/s/GPU`) | `C=128` Wall / Peak (`tok/s/GPU`) | Max Concurrency Wall / Steady Peak (`tok/s/GPU`) |
|---|---|---:|---|---:|---:|---:|
| **B300 `O8b` Champion 🏆** | NVFP4 Hybrid Fused MoE + ReplaySSM + QSA TMA + BF16 KV + DFlash2 | **878.8 mean** *(1,441 Math, 1,132 @ 15K)* | **`201.5 steps/s` / `4.96 ms` / `5.01 ms`** *(`4.39 ms` nsys busy)* | **7,147.5** *(`86.1 SPS`, `max 11.9 ms`)* | **13,574 / 18,158** | **`C=256`: 16,456 / 23,445** *(`100.4/u`, `0` err)* |
| **B300 `O3b` ReplaySSM+QSA** | NVFP4 `swap_ab` + ReplaySSM + QSA TMA + BF16 KV + DFlash2 | 850.6 mean *(1,434 Math)* | `211.9 steps/s` / `4.72 ms` | 6,633.0 | 13,602 / 16,438 | `C=256`: 16,700 / 18,206 |
| **B300 `O7` Native MegaMoE** | NVFP4 `flashinfer_megamoe` (`world_size=1`) + ReplaySSM + QSA TMA | 531.9 mean *(859 Math)* | `~123 steps/s` / `~8.1 ms` | 5,822.9 | 12,066 / 16,554 | *(slower on 1× GPU due to EP overhead)* |
| **B300 `A9` Baseline** | NVFP4 `flashinfer_cutedsl` + FI-GDN 9× + BF16 KV + `MR=128` | 894.0 mean *(1,465 Math)* | `202.1 steps/s` / `4.95 ms` / `5.03 ms` | 5,760.9 *(`76.1 SPS`, `max 13.3 ms`)* | 10,430 / 12,565 | *(capped at `C=128`)* |
| **B300 `B5` FP8 Lossless** | Strict Lossless FP8 + `flashinfer_trtllm` + BF16 KV + DFlash2 | 790.0 mean *(1,254 Math)* | `181.2 steps/s` / `5.52 ms` | 5,056.3 | 9,156 / 10,790 | *(capped at `C=128`)* |
| **PRO 6000 `Exp2A` SGLang** | NVFP4 Marlin W4A16 + GPU PLE + BF16 KV + DFlash2 | **600.5** *(670 Math, 523 @ 15K)* | `100.3 steps/s` / `9.97 ms` | **3,814.7** *(peak `3,903`)* | — | `C=32` CG: 3,815 / `C=96`: 3,372 |
| **PRO 6000 `sgl12` FP8 Lossless** | Strict Lossless FP8 + SM120 Triton + BF16 KV + FP32 SSM + DFlash2 | **519.5 GSM8K / 596.7 Math** | `86.2 steps/s` / `11.60 ms` | `C=16`: 1,230 | — | 91K Radix Hit: **399 ms TTFT, 359 tok/s** |
| **PRO 6000 `exp10b/10d` vLLM** | FP8 + Humming W8A16 + FP16 SSM + NVFP4 KV + MTP `k=2 / k=1` | 276.7 / 254.2 | `118.9 / 142.2 steps/s` (`8.41 / 7.03 ms`) | 2,929 | 6,210 | **`C=448`: 9,251 wall / 10,813 steady** |

Raw JSONL records: [`results/b300/deepinfer_decode_O8b_champion.jsonl`](results/b300/deepinfer_decode_O8b_champion.jsonl), [`results/b300/deepinfer_decode_A9_baseline.jsonl`](results/b300/deepinfer_decode_A9_baseline.jsonl).

---

## Deterministic Decode PPL Regression & Structured Output Verification

Aligned with DeepInfer's `tests/models/offline_decode_ppl.json` (`decode_ppl = exp(-mean(generated token logprobs))` at `temperature=0.0, sampling_seed=42`) and `--check_structured_output` JSON Schema check on B300 `O8b` Champion ([`tests/offline_decode_ppl_b300.json`](tests/offline_decode_ppl_b300.json)):

| Check / Sample (`O8b` Champion, `1× B300 SM103`) | Prompt Toks | Output Toks | `decode_ppl` | Replay Match (2 Runs) | Verification |
|---|---:|---:|---:|---|---|
| **`short_math`** (greedy, seed=42) | 52 | 128 | **`1.067594`** | ✅ Exact (`diff = 0.000000`) | Exact arithmetic (`42,373`) |
| **`short_code`** (greedy, seed=42) | 24 | 128 | **`1.197277`** | ✅ Exact (`diff = 0.000000`) | Clean O(n log n) Python + doctests |
| **`long_16k_niah`** (24.5K context, greedy) | 24,527 | 78 | **`1.402747`** | Non-det batch-off (`diff = 0.082`) | Exact needle recall (`948271`) |
| **JSON Schema Structured Output** | 28 | 29 | — | ✅ Valid JSON + Schema + normal `stop` EOS | `{"gpu":"NVIDIA B300","sm_arch":103,"hbm_gb":275,"verified":true}` |

---

## Evaluation Benchmarks (`Pass@1`)

End-to-end automated evaluation across **8 standard benchmarks (`1,459` evaluated items)** under Qwen4 Thinking sampling (`temperature=1.0, top_p=0.95, top_k=20`, zero external API judges; full breakdown & cross-model comparison vs. DeepSeek-V4.1-Flash and GLM-5.3-Flash in [`docs/EVAL_BENCHMARK_REPORT.md`](docs/EVAL_BENCHMARK_REPORT.md)):

| Domain | Benchmark | Evaluated | **Pass@1 (NVFP4)** | Non-Truncated Acc | Official BF16 Ref |
|---|---|---:|---:|---:|---:|
| **Coding** | **HumanEval** (`openai_humaneval`) | 164 / 164 | **96.34%** | 96.93% | — |
| **Coding** | **MBPP-Sanitized** (`mbpp`) | 257 / 257 | **84.82%** | 87.20% | — |
| **Math** | **GSM8K** (`main/test`) | 200 | **98.00%** | 98.49% | — |
| **Math** | **MATH-500** (`HuggingFaceH4/MATH-500`) | 500 / 500 | **98.00%** *(98.80% semantic)* | 98.59% | — |
| **Math (Olympiad)** | **AIME 2025** (`math-ai/aime25`) | 30 / 30 | **80.00%** | **100.00%** (24/24) | — |
| **Math (Olympiad)** | **AIME 2026** (`math-ai/aime26`) | 30 / 30 | **73.33%** | **91.67%** (22/24) | — |
| **Science (PhD)** | **GPQA Diamond** (`32K` budget) | 198 / 198 | **83.33%** | **90.16%** (165/183) | 86.9% |
| **Multimodal Video** | **VideoIndex** (native `video_url`) | 80 stratified (52 native) | **51.92%** native | — | 52.9% |

---

## Hardware Efficiency Appendix: Complete 2×2 MFU & MBU Summary

While DeepInfer emphasizes Pareto curves and `avg_SPS`, we also track exact **Decode/Prefill × MFU/MBU** via [`scripts/compute_end_to_end_mfu_mbu.py`](scripts/compute_end_to_end_mfu_mbu.py) and live `nsys --cuda-graph-trace=node` traces ([`results/end_to_end_mfu_mbu_summary.json`](results/end_to_end_mfu_mbu_summary.json)):

| Hardware & Stage | Regime | **MBU (Algo / Spec Bus)** | **MFU — Mixed Spec / Emp TC** | Notes |
|---|---|---:|---:|---|
| **B300 `O8b` Decode** | `C=1` / `C=32` / `C=128` / `C=256` Peak | **30.1% / 30.9% / 18.9% / 14.7%** | Exec **0.58% / 7.42% / 14.38% / 17.54%** *(22.85% emp)* · Useful Peak **5.53%** (`6.93%` BF16-eq) | `C=256` crosses BF16 ridge (`365 > 281 FLOP/B`); 64% time in non-GEMM ops (GDN/QSA/HC) |
| **B300 `O8b` Prefill** | `14.5K` Pure GPU Busy (`147.3 ms`, `98.5K tok/s`) | **1.96%** (W+S) / **6.22%** (Eff HBM) | **20.8% Spec / 27.1% Emp** (`26.7%` BF16-eq) | Dense BF16 GEMM **60.6%**, NVFP4 MoE **39.1% Spec / 50.9% Emp**, QSA **5.6%** |
| **PRO 6000 Decode** | `Exp2A` `C=1` / `C=32` · `exp10d` `C=448` | **59.2% / 49.7% · 52.0%** *(60–80% STREAM)* | Exec **1.36% / 14.32% · 15.16%** *(18.03% emp)* · Useful `C=448` **12.20%** (`14.37%` BF16-eq) | `1.8 TB/s` GDDR7 tightly matched to 3B active model (`lm_head`/MoE/GDN ~100% STREAM) |
| **PRO 6000 Prefill** | `Exp2A` `15.3K` Cold E2E (`900 ms`) | **2.78%** (W+S) / **6.06%** (Eff) | **20.7% Spec / 24.3% Emp** | Includes HTTP & tokenizer |

---

## Repository Structure

- [`docs/B300_MFU_MBU_OPT_REPORT.md`](docs/B300_MFU_MBU_OPT_REPORT.md) — B300 Prefill MFU, Decode MBU, MegaMoE (`O7`) vs. Hybrid Dual-Path Fused MoE (`O8`/`O8b`) optimization report & live `nsys` kernel breakdowns
- [`docs/OPERATOR_ROOFLINE_MFU_BW_REPORT.md`](docs/OPERATOR_ROOFLINE_MFU_BW_REPORT.md) — Per-operator MFU & DRAM bandwidth Roofline analysis (PRO 6000 vs. B300)
- [`docs/B300_SM103_REPORT.md`](docs/B300_SM103_REPORT.md) — Initial B300 SM103 transfer study (`A0..A9`, `B0..B5`)
- [`docs/EVAL_BENCHMARK_REPORT.md`](docs/EVAL_BENCHMARK_REPORT.md) — 8-benchmark Coding, Math, PhD Science & Video accuracy scorecard (`1,459` items)
- [`docs/PERFORMANCE_REPORT.md`](docs/PERFORMANCE_REPORT.md) & [`docs/NVFP4_VS_FP8_REPORT.md`](docs/NVFP4_VS_FP8_REPORT.md) — RTX PRO 6000 Blackwell 48-experiment optimization & NVFP4 vs. FP8 A/B reports
- [`docs/images/`](docs/images/) — DeepInfer-style Prefill & Decode Pareto PNG charts (`prefill_pareto_{b300,pro6000}.png`, `decode_pareto_{b300,pro6000}.png`)
- [`configs/`](configs/) — Production launchers ([`start_sglang_b300_nvfp4_dflash2.sh`](configs/start_sglang_b300_nvfp4_dflash2.sh), [`start_sglang_dflash2_lossless.sh`](configs/start_sglang_dflash2_lossless.sh)), SM120 Triton MoE configs, and SGLang patches ([`configs/patches/`](configs/patches/))
- [`tests/offline_decode_ppl_b300.json`](tests/offline_decode_ppl_b300.json) — Deterministic Decode PPL regression fingerprints & JSON Schema check
- [`results/`](results/) & [`scripts/`](scripts/) — Complete raw benchmark JSON/JSONL files, `nsys` analyses, evaluation logs, sweep harnesses, and Pareto plotter ([`scripts/plot_pareto.py`](scripts/plot_pareto.py))
