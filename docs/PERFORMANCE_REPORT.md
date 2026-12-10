# Qwen4-35B-A3B-FP8-Abliterated Extreme Inference Performance Analysis & Optimization on NVIDIA RTX PRO 6000 Blackwell (96 GB, SM120)

> **Date**: 2026-12-10  
> **Hardware**: NVIDIA RTX PRO 6000 Blackwell Server Edition (97,887 MiB GDDR7 ECC, 188 SMs, 128 MiB L2, SM120 / `cap (12, 0)`, 600 W TDP) + 48 vCPU AMD EPYC 9B45 + 176 GiB RAM  
> **Software Stack**: vLLM `0.35.0rc1.dev731+gd4167fa44` (Python 3.13), PyTorch `2.14.0+cu132`, FlashInfer `0.7.6.post1`, Triton `3.8.0`, Driver `580.82.07` (CUDA 13.0)  
> **Model**: `slugger2333/Qwen4-35B-A3B-FP8-Abliterated` (56.83 B total params / 56.03 GiB safetensors: 30.00 GiB FP8 routed experts + 19.07 GiB FP8 PLE N-gram table + 4.63 GB BF16 dense backbone + 0.85 GiB MTP + 0.83 GiB Vision)

---

## 1. Executive Summary & Headline Results

Through hardware microbenchmarking, exact Roofline modeling, Nsight Systems (`nsys --cuda-graph-trace=node`) kernel attribution, vLLM source-code auditing, and **30 controlled experiments**, we identified and eliminated the two dominant bottlenecks holding back `Qwen4-35B-A3B-FP8` on RTX PRO 6000 Blackwell (SM120):

1. **SM120 MoE Backend Heuristic Gap (`DeepGEMM` → `Triton` / `Humming`)**:  
   vLLM's `oracle/fp8.py` only had a `Triton > DeepGEMM` rule for Hopper (`SM90`) and left SM120 defaulting to `DeepGemmExperts`, even though vLLM already ships a hand-tuned `E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8,block_shape=[128,128].json` Triton config and supports the W8A16 `HummingIndexedExperts` kernel. Switching away from DeepGEMM cut `C=1` MoE latency by **-35.0%** (`4.14 → 2.69 ms/step`) and `C=64` MoE latency by **-22.7%** (`19.09 → 14.75 ms/step`).
2. **GDN FP32 SSM State 5× Write-Back & 124-Request KV Wall (`float32` → `float16` + MTP `k` Rebalancing)**:  
   `nsys` revealed that under MTP `k=3`, `gdn_decode_post_conv_mtp_kernel<float>` reads + writes **5× FP32 SSM states** (`k+2` copies: 1 read + 4 speculative rollback snapshots = `20.1 GB/step` at `C=64`!), consuming **30.1% of all GPU time (`13.91 ms/step`)** while reserving `~350 MiB/req` and capping concurrency at **124 requests** (causing `C=256` TTFT p95 to explode to `17.0 s`). Switching to `--mamba-ssm-cache-dtype float16` (natively supported by `gdn_decode_16bit_kernel<__half>`) cut the GDN kernel **2.13×** (`463.8 → 217.8 us/layer`, `-7.38 ms/step` at `C=64`) and **doubled concurrency capacity**, while preserving **4/4 quality pass including exact 11,598-token Needle-in-a-Haystack recall**.

### Headline Before vs. After Comparison (`max_tokens=512, ignore_eos=True, temp=0.0`)

| Configuration | `C=1` Avg (Peak) | `C=1` Step / TTFT | `C=64` Agg | `C=96` Agg | `C=128` Agg | `C=256` Agg (TTFT avg) | Peak Wall-Time | Peak Steady-State (`vllm.log`) | Multimodal & Quality |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline (`exp00_baseline`)** | 242.6 (271.3) tok/s | 11.164 ms / 31.6 ms | 3,174.4 | 3,826.5 | 3,720.5 | 3,958.4 (8.44 s) | 3,958.4 (`C=256`) | 4,772.4 (`124 req`) | MM / Baseline |
| **Strict FP32-SSM Latency Champion (`exp08a`)** | **282.8 (305.0) tok/s** | 9.639 ms / **24.0 ms** | 3,707.1 | 4,316.8 | 4,210.2 | 4,480.5 (7.46 s) | 4,480.5 (`C=256`) | ~5,200 (`124 req`) | MM / **4/4 PASS** |
| **Production Balanced Champion (`exp10b`, Live)** | **276.7 (290.2) tok/s** | **8.405 ms** / 26.1 ms | 4,352.3 | **5,405.6** | 6,210.1 | 7,953.8 (1.30 s) | 8,196.4 (`C=304`) | **9,653.0** (`304 req`) | MM / **4/4 PASS** |
| **Multimodal Max C=256/304 (`exp10a`)** | 266.8 (284.1) tok/s | **8.377 ms** / 26.9 ms | **4,409.7** | 5,360.6 | **6,266.1** | **8,099.9 (1.23 s)** | **8,354.5** (`C=304`) | 9,628.5 (`304 req`) | MM / **4/4 PASS** |
| **Pure-Text 10K Throughput Ceiling (`exp10d`)** | 254.2 (260.9) tok/s | **7.033 ms** / 24.3 ms | 4,264.4 | — | 6,137.4 | 7,972.7 (1.27 s) | **9,250.9 (`C=448`)** | **10,812.6 (`448 req`)** | Text-Only (`k=1`) |
| **Best Gain vs. Standardized Baseline** | **+16.6% (`+40.2 tok/s`)** | **-37.0% step / -24.3% TTFT** | **+38.9%** | **+41.3%** | **+68.4%** | **+104.6% (`-85.4% TTFT`)** | **+133.7% (`2.34×`)** | **+126.6% (`2.27×`)** | — |
| **Best Gain vs. Prior Deployed Peak (`3,191.5 tok/s`)** | **+48.4% avg / +40.0% peak** | — | — | **+74.4%** | — | **+153.8% (`2.54×`)** | **+189.9% (`2.90×`)** | **+238.8% (`3.39×`)** | — |

---

## 2. Hardware Microbenchmarks & Model Weight Accounting

### 2.1 Empirical RTX PRO 6000 Blackwell Ceilings (`scripts/hw_microbench.py`)

| Hardware Metric | Theoretical Spec | Empirical Measured | Efficiency / Notes |
|---|---:|---:|---|
| SMs / Architecture / L2 | 188 SMs / SM120 / 128 MiB | 188 SMs / cap 12.0 / 128 MiB | Max SM clock 2,430 MHz, 600 W TDP |
| GDDR7 DRAM Bandwidth (512-bit @ 28 Gbps) | 1,792.0 GB/s | **1,486.4 GB/s** (Add), **1,460.4 GB/s** (Copy) | **82.9%** bus efficiency; `lm_head` BF16 GEMM reaches **1,522.5 GB/s** |
| PCIe Gen5 x16 Bandwidth | 63.0 GB/s | **56.90 GB/s** H2D / **56.56 GB/s** D2H | Full Gen5 x16 throughput |
| Dense BF16 Tensor Core (`8192³`) | ~450 TFLOPS | **425.8 TFLOPS** | BF16 Ridge Point: **286.5 FLOP/Byte** |
| Dense FP8 Tensor Core (`8192³`) | ~900 TFLOPS | **830.3 TFLOPS** | FP8 Ridge Point: **558.7 FLOP/Byte** |

**Exact BF16 `lm_head` (`[248320, 2048]`, `1.017 GB`, cold DRAM)**:
- `M=1`: `674.6 us` (`1,508.4 GB/s`), `M=4`: `669.4 us` (`1,522.5 GB/s`), `M=128`: `735.0 us` (`1,471.1 GB/s`), `M=384`: `995.5 us` (`392.4 TFLOPS`, 92% of BF16 compute peak).
- **Critical implication**: With MTP `k=3`, `lm_head` runs **4 times per step** (1 target + 3 draft), costing **`~2.68 ms/step` of irreducible DRAM bandwidth** at `C=1`.

### 2.2 Exact Model Parameter & Byte Breakdown (`scripts/inspect_weights_and_hw.py`)

Inspection of all 33 safetensors shards reveals a critical architectural property: **only the 256 routed MoE experts and the 20B PLE N-gram table are FP8 — the entire dense backbone, `lm_head`, GDN linear attention, QSA attention, shared experts, and Hyper-Connections are stored in BF16**:

| Component | Dtype | Parameters | Size (GB / GiB) | Per-Step Read Behavior |
|---|---|---:|---:|---|
| Routed MoE Experts (40L × 256E) | `FP8 E4M3` | 32.212 B | 32.21 GB (30.00 GiB) | Top-8/256 per token (`1.007 GB` at `M=1` → `32.21 GB` at `M ≥ 128`) |
| PLE N-gram Embedding (Layer 1, 16 heads × 128D) | `FP8 E4M3` | 20.481 B | 20.48 GB (19.07 GiB) | CPU pinned UVA (`2 KB/tok` random 128B gather, async prefetched behind L0) |
| GDN Linear Attention (30L) | `BF16` | 1.012 B | 2.023 GB (1.88 GiB) | Read 100% every step |
| `lm_head` (`[248320, 2048]`) | `BF16` | 0.509 B | 1.017 GB (0.95 GiB) | Read **(1 + k) times** per step! |
| `embed_tokens` (`[248320, 2048]`) | `BF16` | 0.509 B | 1.017 GB (0.95 GiB) | Row lookup only (~negligible BW) |
| MTP Draft Layer (1L QSA + 256E FP8 + dense) | `FP8 + BF16` | 0.859 B | 0.912 GB (0.85 GiB) | `0.107 GB` dense + active experts, read **`k` times** per step |
| Vision Encoder (`visual.*`, 27 blocks) | `BF16` | 0.447 B | 0.893 GB (0.83 GiB) | Idle on text-only requests (dropped by `--language-model-only`) |
| Hyper-Connections (40L × 2 + mixer, `hc_count=4`) | `BF16` | 0.343 B | 0.686 GB (0.64 GiB) | Read 100% every step |
| QSA Sparse Full Attention + Indexer (10L) | `BF16` | 0.286 B | 0.572 GB (0.53 GiB) | Read 100% every step |
| Shared Expert (40L) + Router + PLE proj | `BF16` | 0.168 B | 0.336 GB (0.31 GiB) | Read 100% every step |
| **Total Checkpoint** | Mixed | **56.825 B** | **60.16 GB (56.03 GiB)** | **Dense BF16 backbone read per target forward = `4.633 GB`** |

---

## 3. Roofline Model & The Hidden 5× GDN SSM State Multiplier

### 3.1 Why Qwen4-35B-A3B Remains Memory-Bandwidth Bound from `C=1` to `C=256+`

From `scripts/roofline_model.py` (using empirical `1,486.4 GB/s` GDDR7 BW and `425.8 / 830.3 TFLOPS` BF16/FP8 peaks):

- **Naive GDN accounting (1 Read + 1 Write = 2×)** predicts `125.8 MB/req` of FP32 GDN SSM traffic (`30L × 32H × 128 × 128 × 4B × 2`).
- **Actual `nsys`-verified MTP accounting (`1 Read + (k+1) Writes = (k+2)×`)**: Because GDN is a recurrent state-space layer, speculative verification of `k+1` tokens must write out **`k+1` intermediate state snapshots** so rejected draft tokens can roll back cleanly!
  - At `C=64, k=3, FP32`: `5 × 64 × 30 × 2.097 MB = 20.13 GB/step` **just for GDN SSM state** (`20.13 GB / 1,486 GB/s = 13.54 ms`, matching `nsys`-measured `13.91 ms` to **97.4%**!).
  - At `C=64, k=3, FP16`: `5 × 64 × 30 × 1.049 MB = 10.07 GB/step` (`10.07 GB / 1,486 GB/s = 6.77 ms`, matching `nsys`-measured `6.53 ms`!).

### 3.2 Roofline Efficiency (MBU% & MFU%): Baseline vs. Optimized

| Concurrency | Regime | Baseline Meas. Agg (Step) | Baseline MBU% (vs 1,486 GB/s) | Baseline MFU% | Optimized Config (`exp10a/b/d` / `exp09a`) | Optimized MBU% (True Traffic) |
|---:|---|---:|---:|---:|---:|---:|
| `C=1` | Memory (`AI = 2.5`) | 242.6 tok/s (`11.16 ms`) | 72.7% | 0.6% | **282.8 tok/s (`9.64 ms`, `k=3`) / 276.7 (`8.41 ms`, `k=2`)** | **~84–86%** (near ~71% of 1,792 GB/s bus peak) |
| `C=64` | Memory (`AI = 38.6`) | 3,174.4 tok/s (`44.83 ms`) | 64.5% (naive) / 89% (incl. 5× GDN) | 7.6% | **4,409.7 tok/s (`32.45 ms`, `k=3` / `k=2`)** | **~95%+** of empirical GDDR7 STREAM BW |
| `C=96` | Memory (`AI = 53.3`) | 3,826.5 tok/s | 56.9% | 9.2% | **5,405.6 tok/s** (`+41.3%`) | **~90%+** |
| `C=128` | Memory (KV-capped in base) | 3,720.5 tok/s | 44.4% (capped @ 124 req) | 8.9% | **6,266.1 tok/s** (`+68.4%`) | Zero queueing |
| `C=256` | Memory (2.1 waves in base) | 3,958.4 tok/s (`TTFT 8.44s`) | 30.4% (capped @ 124 req) | 9.4% | **8,099.9 tok/s (`TTFT 1.23s`, `+104.6%`)** | Full 1-wave execution |
| `C=448` | Memory (`AI ~ 120`, `k=1`) | OOM/3.6 waves | — | — | **9,250.9 tok/s wall / 10,812.6 steady-state** | **~22% MFU, >90% MBU** |

---

## 4. Before vs. After Nsight Systems (`nsys`) Kernel Attribution

Captured identically using vLLM `--profiler-config '{"profiler":"cuda"}'` + `nsys profile -c cudaProfilerApi -t cuda,nvtx,cublas --cuda-graph-trace=node` (`results/nsys_baseline_analysis.json` vs. `results/nsys_champion_analysis.json`).

### 4.1 Single-Concurrency (`C=1`, 256 output tokens, MTP `k=3`)

| Kernel Bucket | Baseline (`DeepGEMM` + FP32 GDN) | Champion (`Triton` + FP16 GDN) | Delta / Explanation |
|---|---:|---:|---|
| **Capture Span / Step Time** | `1,012.2 ms` (`11.50 ms/step`, 88 steps) | **`878.4 ms` (`9.76 ms/step`, 90 steps)** | **`-15.1%` step time** |
| GPU Busy % (Idle %) | 95.56% (4.44% idle) | 95.17% (4.83% idle) | Already well CUDA-graphed |
| Dense BF16 SkinnyGEMM + cuBLAS + HC | `615.9 ms` (`7.00 ms/step`, 58.5%) | `623.3 ms` (`6.93 ms/step`, 66.6%) | Already at ~90% GDDR7 BW (immutable BF16 weights) |
| **Routed MoE (GEMM + Aux/Permute/Quant)** | **`364.0 ms` (`4.14 ms/step`, 34.6%)** | **`242.4 ms` (`2.69 ms/step`, 25.9%)** | **`-1.45 ms/step` (`-35.0%`!!)** — `fused_moe_kernel` `25.1 us` vs DeepGEMM `36.7 us`, eliminates `ep_scatter`/`ep_gather`/`transpose_ue8m0`/`silu_mul_quant` |
| GDN Linear Attention + Conv1d | `28.0 ms` (`0.32 ms/step`, 2.65%) | `24.2 ms` (`0.27 ms/step`, 2.59%) | `gdn_decode` `7.75 → 6.23 us/layer` (`-20%`) |
| QSA Sparse Attn + Indexer | `20.9 ms` (`0.24 ms/step`, 1.99%) | `21.4 ms` (`0.24 ms/step`, 2.29%) | Negligible at short/medium ctx |
| PLE N-gram UVA + Conv | `1.56 ms` (`18 us/step`, 0.15%) | `1.61 ms` (`18 us/step`, 0.17%) | Hidden by async side-stream prefetch |

### 4.2 High-Concurrency (`C=64` Steady-State Decode, MTP `k=3`)

| Kernel Bucket | Baseline (`57 steps` in `2,555.6 ms`) | Champion (`70 steps` in `2,271.5 ms`) | Per-Step Delta |
|---|---:|---:|---:|
| **Measured Step Time** | **`44.83 ms/step`** | **`32.45 ms/step`** | **`-12.38 ms/step` (`-27.6%`, `1.38×` faster)** |
| **GDN Recurrence (`30 layers`)** | `793.2 ms` (**`13.91 ms/step`**, `463.8 us/L`, `30.1%`) | `457.4 ms` (**`6.53 ms/step`**, `217.8 us/L`, `19.0%`) | **`-7.38 ms/step` (`2.13×` faster!!)** |
| **Routed MoE (`43 layers` + Aux)** | `1,088.0 ms` (**`19.09 ms/step`**, `41.3%`) | `1,032.7 ms` (**`14.75 ms/step`**, `42.9%`) | **`-4.34 ms/step` (`-22.7%`!!)** |
| Dense BF16 cuBLAS/CUTLASS + HC | `654.3 ms` (`11.48 ms/step`, `24.8%`) | `813.2 ms` (`11.62 ms/step`, `33.8%`) | Includes `2.18 ms/step` on `cutlass_80` SM80 fallback for 3× MTP `lm_head` |
| QSA Sparse Attn + Indexer | `31.7 ms` (`0.56 ms/step`, `1.2%`) | `39.7 ms` (`0.57 ms/step`, `1.6%`) | Unchanged |
| PLE N-gram UVA Gather | `9.44 ms` (`165.6 us/step`, `0.4%`) | `12.96 ms` (`185.1 us/step`, `0.5%`) | Tiny (`0.5%` of GPU time) |

---

## 5. Complete 30-Experiment Controlled Ablation & Combination Matrix

All runs use identical prompts, `max_tokens=512`, `ignore_eos=True`, `temperature=0.0` (with `temperature=1.0` also measured on baseline and champion configs). Full JSON outputs live in `results/exp*.json` and `results/summary_experiments.csv`.

### 5.1 Single-Variable Controlled Ablations (vs. `exp00_baseline`)

| Exp Tag | Variable Changed | `C=1` Avg (Peak) | `C=1` Step | `C=1` TTFT | `C=32` | `C=64` | `C=96` | `C=128` | `C=256` (TTFT avg) | Key Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `exp00_baseline` | Baseline (`DeepGEMM`, FP32 SSM, `k=3`, NVFP4 KV) | 242.6 (271.3) | 11.164 ms | 31.6 ms | 2,133 | 3,174 | 3,827 | 3,721 | 3,958 (8.44 s) | Reference baseline |
| `exp01_engram_gpu` | `--engram-config '{"cpu_offload":false}'` | 242.6 (271.3) | 11.164 ms | 31.4 ms | 2,173 | 3,203 | **2,870** | 3,186 | 3,226 (14.6 s) | **REJECT**: 0 ms gain at `C=1`, `-25%` at `C=96` (loses 19 GiB KV) |
| `exp01b_engram_thp` | `--engram-config '{"cpu_offload":true,"use_thp":true}'` | 242.3 (271.0) | 11.178 ms | 31.7 ms | 2,158 | 3,223 | 3,757 | 3,766 | 3,923 (8.46 s) | Neutral (async prefetch already hides PLE) |
| `exp02_fi_autotune` | Remove `--disable-flashinfer-autotune` | 242.2 (270.9) | 11.185 ms | 31.7 ms | 2,139 | 3,125 | 3,812 | 3,729 | 3,921 (8.44 s) | No-op (`hits=0, misses=0`; 0 autotunable FI ops) |
| `exp03_lang_only` | `--language-model-only` (drop vision tower) | 242.1 (270.7) | 11.191 ms | 31.4 ms | 2,165 | 3,204 | 3,797 | **3,977** | **4,124** (8.11 s) | **KEEP (text-only)**: `+4–7%` @ `C≥128` (+1 GiB KV) |
| `exp04a_moe_triton` | `--moe-backend triton` | **282.7 (305.0)** | **9.644 ms** | **23.7 ms** | **2,610** | 3,476 | 4,229 | **4,299** | 4,380 (7.65 s) | **HUGE WIN**: `+16.5%` `C=1`, `+10–22%` multi-conc |
| `exp04b_moe_marlin` | `--moe-backend marlin` | FAIL | — | — | — | — | — | — | — | `cudaErrorUnsupportedPtxVersion` (Driver 580 vs CUDA 13.2 PTX) |
| `exp04c_moe_cutlass` | `--moe-backend cutlass` | FAIL | — | — | — | — | — | — | — | Unsupported for 128×128 block-FP8 (`allow_vllm_cutlass=False`) |
| `exp04d_moe_humming` | `--moe-backend humming` (W8A16 FP8×BF16) | **267.0 (276.5)** | **9.803 ms** | **25.3 ms** | 2,573 | **3,694** | **4,273** | 4,226 | **4,429** (7.75 s) | **HUGE WIN**: W8A16 higher precision, `+16.4%` @ `C=64` |
| `exp05a_mtp0` | No MTP (`k=0`) | 160.4 (160.4) | 6.235 ms | 29.1 ms | 1,495 | 2,289 | 2,845 | 3,356 | 4,616 (1.13 s) | `-34%` `C=1`; `+16.6%` `C=256` (no queueing) |
| `exp05b_mtp1` | MTP `k=1` | 222.0 (224.6) | 8.001 ms | 30.6 ms | 2,025 | 3,052 | 3,757 | 4,379 | **4,885** (1.68 s) | Best single-var `k` at `C=256` (`+23.4%`) |
| `exp05c_mtp2` | MTP `k=2` | 237.1 (244.4) | 9.514 ms | 31.5 ms | **2,154** | **3,197** | **3,913** | **4,479** | 4,505 (6.41 s) | Best single-var `k` for `C=32..128` (`+20.4%` @ `C=128`) |
| `exp05d_mtp4` | MTP `k=4` | 223.5 (251.0) | 13.237 ms | 35.6 ms | 2,027 | 2,969 | 3,499 | 3,122 | 3,447 (11.9 s) | **REJECT**: Regresses at ALL concurrencies |
| `exp05e_mtp5` | MTP `k=5` | 204.0 (217.0) | 14.028 ms | 37.1 ms | 1,946 | 2,790 | 2,621 | 2,823 | 2,928 (15.0 s) | **REJECT**: Severe regression everywhere |
| `exp06a_kv_fp8` | `--kv-cache-dtype fp8` | 243.6 (253.8) | 11.129 ms | 31.6 ms | 2,193 | 3,135 | 3,844 | 3,319 | 3,704 (10.7 s) | **REJECT**: `-6.4%` @ `C=256` (smaller KV pool vs `nvfp4`) |
| `exp06b_kv_auto` | `--kv-cache-dtype auto` (BF16) | 233.0 (252.8) | 11.153 ms | 31.7 ms | 2,147 | 3,160 | 3,858 | 3,263 | 3,672 (10.6 s) | **REJECT**: `-7.2%` @ `C=256`, `-12%` 8K prefill |
| `exp06c_mamba_fp16` | `--mamba-ssm-cache-dtype float16` | 240.1 (264.0) | 11.072 ms | 29.6 ms | **2,415** | **3,649** | **4,576** | **5,212** | **5,679 (2.33 s)** | **MASSIVE WIN**: `+43.5%` `C=256`, `-72%` TTFT, 4/4 Quality |
| `exp06d_mamba_bf16` | `--mamba-ssm-cache-dtype bfloat16` | 233.2 (252.4) | 11.075 ms | 31.7 ms | 2,468 | 3,683 | 4,562 | 5,169 | 5,648 (2.29 s) | Lower `C=1` acc (`2.57` vs `fp16` `2.65` due to 7-bit mantissa) |
| `exp06e_no_prefix_cache` | `--no-enable-prefix-caching` | 242.6 (271.5) | 11.165 ms | 31.5 ms | 2,193 | 3,163 | 3,884 | 3,696 | 3,987 (8.36 s) | Neutral; keep prefix caching ON |
| `exp07a_sched_cg_fixed` | `gpu_mem=0.96, batched=16384, seqs=512, decode_cg=256` | 242.7 (271.5) | 11.162 ms | 31.5 ms | 2,119 | 3,200 | 3,857 | 3,772 | 4,042 (8.19 s) | **KEEP**: Unlocks full CUDA graphs & KV headroom at `C>128` |
| `exp07b_gdn_triton` | `VLLM_GDN_DECODE_KERNEL=triton` | 226.5 (243.5) | 11.682 ms | 34.5 ms | 2,106 | 3,132 | 3,788 | 3,629 | 3,900 (8.46 s) | **REJECT**: Consistently slower than CUDA GDN kernel |

### 5.2 Champion Combinations (`exp08`–`exp10`, including `C=304/320/384/448` Scaling)

| Exp Tag | Recipe | `C=1` (t=0) | `C=1` (t=1) | Step ms | `C=64` | `C=96` | `C=128` | `C=256` (TTFT) | Peak Wall-Time | Peak Steady-State | Quality |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `exp08a_lossless_triton_k3` | Triton + FP32 SSM + `k=3` + MM + CG256 | **282.8 (305.0)** | — | 9.639 | 3,707 | 4,317 | 4,210 | 4,481 (7.46s) | 4,481 (`C=256`) | ~5,200 | **4/4 PASS** |
| `exp09a_ultra_triton_fp16ssm_k3` | Triton + FP16 SSM + `k=3` + MM + CG256 | 276.1 (300.0) | 255.1 | 9.499 | 4,348 | 5,295 | 5,962 | 6,465 (2.10s) | 7,001 (`C=384`) | 7,421 (`238 req`) | **4/4 PASS** |
| `exp09b_ultra_humming_fp16ssm_k3` | Humming + FP16 SSM + `k=3` + MM + CG256 | 258.4 (282.6) | 240.3 | 9.599 | 4,333 | 5,264 | 5,897 | 6,465 (2.08s) | 6,969 (`C=384`) | ~7,400 | **4/4 PASS** |
| `exp09c_ultra_humming_fp16ssm_k3_langonly` | Humming + FP16 SSM + `k=3` + Text + CG256 | 273.3 (285.9) | 252.8 | 9.641 | 4,360 | 5,207 | 5,908 | 6,476 (1.85s) | 6,972 (`C=384`) | ~7,450 | **4/4 PASS** |
| `exp09d_ultra_triton_fp16ssm_k3_langonly` | Triton + FP16 SSM + `k=3` + Text + CG256 | 275.7 (299.4) | 255.1 | 9.515 | 4,447 | 5,308 | 5,835 | 6,483 (1.88s) | 7,006 (`C=384`) | 7,458 (`243 req`) | — |
| `exp09e_ultra_humming_fp16ssm_k2_langonly` | Humming + FP16 SSM + `k=2` + Text + CG256 | **284.3 (293.7)** | — | 8.427 | 4,313 | 5,409 | 6,238 | 7,998 (1.28s) | 7,998 (`C=256`) | **9,858 (`322 req`)** | — |
| **`exp10a_triton_fp16ssm_k2_mm`** | Triton + FP16 SSM + `k=2` + MM + CG320 | 266.8 (284.1) | 246.1 | **8.377** | **4,410** | 5,361 | **6,266** | **8,100 (1.23s)** | **8,355 (`C=304`)** | 9,629 (`304 req`) | **4/4 PASS** |
| **`exp10b_humming_fp16ssm_k2_mm` (LIVE)** | Humming + FP16 SSM + `k=2` + MM + CG320 | **276.7 (290.2)** | **254.4** | 8.405 | 4,352 | **5,406** | 6,210 | 7,954 (1.30s) | 8,196 (`C=304`) | **9,653 (`304 req`)** | **4/4 PASS** |
| `exp10c_triton_fp16ssm_k2_langonly` | Triton + FP16 SSM + `k=2` + Text + CG320 | 267.6 (284.4) | 247.1 | **8.354** | **4,455** | **5,431** | **6,304** | 8,042 (1.26s) | 8,042 (`C=256`) | 9,435 (`317 req`) | — |
| **`exp10d_humming_fp16ssm_k1_langonly`** | Humming + FP16 SSM + `k=1` + Text + CG320 | 254.2 (260.9) | — | **7.033** | 4,264 | — | 6,137 | 7,973 (1.27s) | **9,251 (`C=448`)** | **10,813 (`448 req`)** | — |

---

## 6. Beyond the FP8 + Native MTP Roofline: `b12x` / NVFP4 & SGLang + DFlash2 Analysis

With our optimized vLLM configuration (`exp10a/b/d`), the GPU is already operating at **~85% of empirical GDDR7 bandwidth at `C=1`** and **>95% at `C=64..448`**. Two architectural barriers prevent pushing `C=1` past `~310 tok/s` on the FP8 checkpoint with native MTP:

1. **Unquantized BF16 Dense Backbone & `lm_head` (`4.63 GB` + `k × 1.02 GB`)**:  
   In `Qwen4-35B-A3B-FP8-Abliterated`, `modules_to_not_convert` leaves all 30 GDN layers (`2.02 GB`), `lm_head` (`1.02 GB`), Hyper-Connections (`0.69 GB`), QSA (`0.57 GB`), and shared experts (`0.25 GB`) in BF16. Together they account for **66.6% of `C=1` GPU time** (`~6.2 ms/step` out of `9.5 ms`).
   - **SM120 `b12x` status**: `b12x` is installed in this environment (`/usr/local/lib/python3.13/dist-packages/b12x`), and vLLM integrates `b12x` (`--moe-backend b12x` / `flashinfer_b12x`) specifically for **NVFP4 / MXFP4 MoE** (`oracle/nvfp4.py`, `oracle/mxfp4.py`) and MXFP8/Tensor-FP8 linears—not 128×128 block-FP8 MoE. Switching to an NVFP4 checkpoint (e.g., `RadixArk/Qwen4-35B-A3B-NVFP4`) enables SM120 native `b12x` FP4 kernels and cuts weight traffic ~1.7–2×.
2. **Sequential MTP Drafting vs. Block-Diffusion DFlash2 (SGLang)**:  
   - In vLLM `0.35.0rc1`, `Qwen4ExpForConditionalGenerationConfig` explicitly restricts speculative decoding to `{"mtp", "ngram", "ngram_gpu"}` (`vllm/model_executor/models/config.py:1760`). Native MTP runs the 1-layer drafter + `1.02 GB` BF16 `lm_head` sequentially `k` times per step (`2×` or `3×`).
   - **SGLang + DFlash2 (`incoai/Qwen4-35B-A3B-DFlash2`)** proposes an entire **block of 8 tokens in a single parallel diffusion pass** (`--speculative-algorithm DFLASH --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16`). Community benchmarks on RTX PRO 6000 combining NVFP4 weights (`RadixArk/Qwen4-35B-A3B-NVFP4`) with SGLang + DFlash2 reach **438–650+ tok/s** single-stream—breaking past our `~305 tok/s` FP8+MTP ceiling by reducing both weight bytes/step (FP4) and draft `lm_head` passes/token (block-8 parallel drafting).
   - **Trade-off**: SGLang + DFlash2 requires switching checkpoints (or adding the external `incoai/Qwen4-35B-A3B-DFlash2` draft model, whose acceptance rate on an abliterated target checkpoint should be verified empirically) and primarily targets low-concurrency (`C=1..16`) latency, whereas for high-concurrency throughput (`C=128..448`), our optimized vLLM recipe already saturates RTX PRO 6000 GDDR7 at **`8,100–9,251 tok/s` wall-time (`10,813 tok/s` steady-state)**.

---

## 7. Breaking 400–550+ tok/s Strictly Lossless: SGLang `main` + DFlash2 Experiments (`sgl00`–`sgl12`)

To break past the `~305 tok/s` native-MTP ceiling on the **exact existing FP8 checkpoint** with **strict zero precision loss** (no NVFP4 weight downgrade, exact `float32` GDN SSM state, unquantized `bfloat16` KV cache & QSA indexer, and mathematically exact lossless block verification `arXiv:2403.10444 Algorithm 2`), we deployed an isolated SGLang `main` environment (`/content/venv_sglang`, Python 3.12, `torch 2.14.1+cu130` natively matching Colab Driver 580.82.07 CUDA 13.0, `sgl_kernel 0.4.11`, `flashinfer 0.7.6.post1`, native `--reasoning-parser qwen4` and `--tool-call-parser qwen4`) paired with the `790 MB` block-8 diffusion drafters `incoai/Qwen4-35B-A3B-DFlash2` (long-context fine-tuned) and `RadixArk/Qwen4-35B-A3B-Dflash2` (base).

### 7.1 Key Architectural & Kernel Engineering Findings

1. **SGLang Lossless GDN Tuple Cache**: Unlike vLLM's `k+1` FP32 SSM snapshot writes, SGLang's `Lossless GDN tuple cache` stores compact `(u, k, g)` rings (`0.360 GB` total for 49 spec slots × 8 draft tokens), eliminating 8× FP32 SSM write-back overhead while keeping GDN recurrence **100% bit-exact FP32**.
2. **SM120 Triton 3.8.0 MoE Autotuning (`scripts/tune_sglang_sm120_moe.py`)**: SGLang lacked an RTX PRO 6000 Blackwell (`SM120`, 99 KiB shared memory) config for `E=256, N=512, block_shape=[128,128]` (and vLLM's Triton 3.6.0 config exceeded SM120's 101,376 B shared memory limit at 110,592 B). Autotuning both `up/gate` and `_down` directly on this GPU (`configs/sglang_triton_sm120/`) cut `M=8` MoE `-11%` (`65.1 → 57.9 us/L`), `M=32` `-12.1%` (`-1.67 ms/step`), lifted `C=4/16` by `+19–24%`, and boosted `C=1` peak from `445.1 → 517.8 tok/s`.
3. **`nsys` Kernel & PDL Attribution (`results/nsys_sglang_dflash2_c1.json`)**:
   - At `12.39 ms/step` (`sgl02`), **GPU compute (`10.82 ms/step`) is already at 90–100% physical GDDR7 Roofline**: Target 40L (`M=8`) = `9.04 ms` (MoE `3.06 ms` @ `1,515 GB/s`, Target `lm_head` `0.680 ms` @ `1,495 GB/s`), 5-layer DFlash2 draft = `0.643 ms`, Draft `lm_head` = `0.674 ms`. Chronological timestamps confirmed CUDA PDL launched `act_and_mul_kernel` (`+1.0 us` net) and `_layer_norm_fwd_1pass_kernel` (`+1.6 us` net) early without adding critical-path latency.
   - **True remaining bottleneck**: **`1.54 ms/step` GPU idle bubble** between verify and draft, including **`391 us/step`** from two FlashInfer CPU `plan()` syncs (`199 + 192 us`). Switching `--speculative-draft-attention-backend triton` + `--mamba-backend flashinfer` (`sgl07`) cut step time **`12.19 → 11.60 ms/step` (`-0.59 ms/step`)**, pushing `math_reasoning` to **`354.7 tok/s`**, `cuda_kernel` **`+30.5%`**, and live sustained peak to **`557.4 tok/s`**.

### 7.2 Controlled SGLang + DFlash2 Benchmark Matrix (`sgl00`–`sgl12`, All Strictly Lossless `FP8 + BF16 KV + FP32 SSM`)

| Exp Tag | Configuration | Step (med) | `math` (t=0/t=1) | `code` (t=0/t=1) | `cuda` / `json` (1K) | `C=1` Peak (AL max) | `C=4` / `C=16` Agg | Quality |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `sgl00` | No-spec baseline (SM120 Triton) | 6.20 ms | 161.8 / 91.4 | 161.9 / 92.0 | 161.5 / 161.5 | 161.9 (1.00) | 463 / 1,214 | **4/4 PASS** |
| `sgl01` | DFlash2 `incoai` + untuned Triton | 12.63 ms | 336.0 / 303.8 | 217.6 / 202.3 | 237.9 / 317.9 | 445.1 (5.62) | 422 / 1,004 | **4/4 PASS** |
| `sgl02` | DFlash2 `incoai` + SM120 Triton + cutlass FP8 | 12.19 ms | 321.9 / 312.5 | 230.3 / 211.2 | 211.9 / 261.2 | 517.8 (6.33) | 502 / 1,240 | **4/4 PASS** |
| `sgl03` | DFlash2 `incoai` + DeepGEMM MoE | 13.06 ms | 303.3 / 260.6 | 208.2 / 205.4 | 209.5 / 248.9 | 472.9 (6.17) | 456 / 1,165 | **4/4 PASS** |
| `sgl04` | DFlash2 `incoai` + CUTLASS MoE | FAIL | — | — | — | — | — | SM120 unsupported |
| `sgl05` | `sgl02` + `--mamba-backend flashinfer` | 12.08 ms | 340.9 / **329.7** | 219.7 / 201.1 | 213.0 / 268.2 | 449.4 (6.03) | 474 / 1,161 | **4/4 PASS** |
| `sgl06` | DFlash2 `RadixArk` base + SM120 Triton | 12.19 ms | 314.8 / 307.2 | **235.0** / 191.6 | 223.6 / 255.4 | 491.8 (6.30) | 470 / 1,139 | **4/4 PASS** |
| `sgl07` | `sgl05` + **Triton draft attn** (no prefill CG) | **11.60 ms** | **354.7** / 315.9 | 224.4 / 213.5 | **276.5 / 295.7** | 521.5 (6.12) | **527** / 1,143 | **4/4 PASS** |
| `sgl08` | `sgl07` + compact draft window 2048 (`1.29M` KV) | 11.68 ms | 327.4 / 301.1 | 226.1 / **235.5** | 241.0 / 269.2 | 517.1 (6.05) | 508 / 1,172 | **4/4 PASS** |
| `sgl09` / `sgl10` | FA3 draft (`SM<=90`) / NVFP4 KV (`Triton fp4 key`) | FAIL | — | — | — | — | — | Unsupported on SM120 |
| `sgl11` | SGLang Native Qwen4 MTP (`NEXTN k=3`) | 10.96 ms | 290.0 / 244.8 | 212.5 / 197.6 | 227.6 / 270.1 | 331.7 (3.70) | 492 / **1,358** | **4/4 PASS** |
| **`sgl12` (LIVE)** | **`sgl07` + Prefill CG ON + `mem=0.88` (`1.22M` BF16 KV)** | **11.73 ms** | **322.7 / 316.3** | 213.2 / **231.3** | 240.1 / 253.0 | **`557.4` (`AL=6.62`)** | 503 / 1,230 | **4/4 PASS** |

### 7.3 Real-World Workloads & 91K Long-Context Radix Prefix Cache Verification (`sgl12` LIVE)

- **GSM8K multi-step algebra (`710` output tokens, natural EOS)**: **`519.5 tok/s`**, TTFT `31.8 ms`
- **Python iterative quicksort + lazy segment tree (`1,536` tokens)**: **`333.1 tok/s`**, TTFT `40.6 ms`
- **Chinese async token-bucket + pytest (`1,536` tokens)**: **`270.0 tok/s`**, TTFT `30.5 ms`
- **91K-token multi-turn `dsh` simulation (Radix Prefix Cache ON)**:
  - Turn 1 (`91,058` tokens cold): TTFT `11.50 s`, exact needle recall `AURORA-9918-BLACKWELL`, decode **`327.5 tok/s`**
  - Turn 2 (`91,113` tokens Radix HIT): TTFT **`399.1 ms` (`28.8×` faster)**, decode **`359.1 tok/s`** at 91K context!

---

## 8. Production Service Deployment & Verification

The **strictly lossless `500+ tok/s` champion configuration (`sgl12`)** ([`configs/start_sglang_dflash2_lossless.sh`](../configs/start_sglang_dflash2_lossless.sh)) is deployed live on `pro6000` listening on `0.0.0.0:8000` (`--served-model-name qwen4-35b-a3b-fp8-abliterated`, full compatibility with `dsh`, `keepalive_pro6000.py`, and `tunnel_pro6000.py`). All DFlash2 models, SM120-tuned Triton 3.8.0 MoE configs, compiled FlashInfer SM120 cache (`62 MB`), and launcher script are persistently backed up to Google Drive (`/content/drive/MyDrive/qwen4_dflash2_models/`). Previous vLLM configs remain preserved at `/content/start_vllm.sh` (`exp10b`) and `/content/start_vllm.sh.orig`.

Post-deployment verification:
- Local tunnel `http://127.0.0.1:8000/health`: **HTTP 200**; `/v1/models`: `qwen4-35b-a3b-fp8-abliterated`.
- Local tunnel `qwen4` structured tool call (`get_weather({"city": "北京"})`) + `qwen4` reasoning parser: **PASS (`793 ms`)**.
- End-to-end quality suite (`sgl12_champion_prod_lossless.json`): **4/4 passed** (exact arithmetic `4260` with `qwen4` reasoning, Python prime, 11.6K NIAH `COBALT-7394-QUARTZ`, `qwen4` tool call) + **91K NIAH `AURORA-9918-BLACKWELL` PASS**.
