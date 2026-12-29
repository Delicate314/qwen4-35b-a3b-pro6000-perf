#!/usr/bin/env python3
from __future__ import annotations
"""
Compute exact end-to-end 2x2 Utilization Matrix (MFU % and MBU % for BOTH Decode and Prefill)
for Qwen4-35B-A3B across RTX PRO 6000 Blackwell (SM120) and NVIDIA B300 SXM6 AC (SM103),
including Before (A9) vs After (O2 / O3 / O3b) B300 optimization proof from live nsys traces.

Definitions (transparent, zero hand-waving):
  - Active parameters per output token (excluding 20B PLE lookup table):
      * Dense BF16 backbone (excl. lm_head): 1.8082 B params (3.6164 GB)
      * lm_head BF16:                        0.5086 B params (1.0171 GB)
      * Routed MoE active (40L x top-8/256): 1.0066 B params (1.0066 GB FP8 / 0.5662 GB NVFP4)
      * Total active linear params / token:  3.3234 B params -> 6.647 GFLOP/tok
        (Dense BF16 linear = 4.6335 GFLOP/tok, Routed MoE linear = 2.0133 GFLOP/tok)
      * Plus GDN recurrence + QSA top-2048 sparse attention (included in Prefill & Decode).

  - Decode MBU (Model Bandwidth Utilization):
      * Physical Step MBU (%): Actual DRAM bytes moved per step (weights + draft + actual GDN SSM
        read/write multiplier + QSA KV gather) / step_ms / Bus_Peak (8,000 GB/s spec / 7,027 GB/s STREAM).
      * Algorithmic Useful MBU (%): Minimum-necessary algorithmic bytes per step (weights read once +
        draft + 2x GDN state R/W + visible QSA KV read, stripping redundant intermediate writes and
        zero-fill waste) / step_ms / Bus_Peak. Directly measures how efficiently HBM3e moves useful state.

  - Decode MFU (Model FLOPs Utilization):
      * Useful Output MFU (%):    useful_output_tps * FLOPs_per_tok / Peak_TC (Mixed-Prec & BF16-equiv).
      * Executed Verify+Draft MFU (%): total Tensor-Core FLOPs actually executed across all (C * blk)
        verified tokens + DFlash2/MTP draft tokens / step_ms / Peak_TC.

  - Prefill MFU (Model FLOPs Utilization):
      * Exact BF16 (dense linear + GDN chunked + QSA top-2048 sparse) + MoE FLOPs divided by
        pure-prefill GPU busy time (from nsys SQLite burst isolation) and E2E TTFT.

  - Prefill MBU (Model Bandwidth Utilization):
      * Weight+State Prefill MBU (%): Minimum algorithmic weight reads (n_chunks * active weights) +
        KV cache write + GDN state write / t_prefill / Bus_Peak. Quantifies how compute-bound prefill is
        and shows single-chunk halving redundant MoE weight reloads (44.5 GB -> 23.1 GB).
      * Total Effective Prefill MBU (%): Adds intermediate BF16 activation / 4-stream HyperConnections /
        RMSNorm / QSA K-V streaming traffic (~3.45 MB/token across 40 layers, i.e. ~50 GB @ 14.5K) to
        reflect real HBM3e traffic during prefill.
"""
import json
import pathlib

ROOT = pathlib.Path("/Users/rudy/Downloads/qwen4-35b-a3b-pro6000-perf")

HW = {
    "pro6000": {
        "name": "RTX PRO 6000 (SM120)",
        "bw_spec": 1792.0,
        "bw_emp": 1486.4,
        "bf16_spec": 500.0,
        "bf16_emp": 425.8,
        "fp8_spec": 1000.0,
        "fp8_emp": 790.0,
        "fp4_spec": 2000.0,
        "fp4_emp": 1500.0,
    },
    "b300": {
        "name": "NVIDIA B300 (SM103)",
        "bw_spec": 8000.0,
        "bw_emp": 7027.1,
        "bf16_spec": 2250.0,
        "bf16_emp": 1727.3,
        "fp8_spec": 4500.0,
        "fp8_emp": 3359.0,
        "fp4_spec": 6750.0,
        "fp4_emp": 5186.7,
    },
}

# Exact model constants from safetensors audit
DENSE_NO_LMHEAD_BYTES = 3.6164e9    # 1.8082B BF16 params
LMHEAD_BYTES          = 1.0171e9    # 0.5086B BF16 params
DENSE_TOTAL_BYTES     = 4.6335e9    # 2.3168B BF16 params
ROUTED_FP8_BYTES      = 32.2123e9   # 32.212B params (40L x 256E)
ROUTED_NVFP4_BYTES    = 18.1194e9   # 32.212B params * 0.5625 B/param
DFLASH2_DRAFT_BYTES   = 0.78e9      # 5L BF16 draft model
DFLASH2_LMHEAD_BYTES  = 1.0171e9    # Shared lm_head read in draft
MTP_LAYER_DENSE_BYTES = 0.1068e9
MTP_LAYER_FP8_BYTES   = 0.8053e9

FLOP_BF16_PER_TOK = 2.0 * (DENSE_TOTAL_BYTES / 2.0)        # 4.6335 GFLOP/tok
FLOP_MOE_PER_TOK  = 2.0 * (ROUTED_FP8_BYTES * 8.0 / 256.0) # 2.0133 GFLOP/tok
FLOP_TOT_PER_TOK  = FLOP_BF16_PER_TOK + FLOP_MOE_PER_TOK   # 6.6468 GFLOP/tok


def e_eff(m: int, n: int = 256, k: int = 8) -> float:
    return n * (1.0 - (1.0 - k / n) ** m)


def decode_metrics(
    label: str,
    hw_key: str,
    quant: str,               # "fp8" | "nvfp4"
    conc: int,
    tps_out: float,           # system output tok/s (steady or wall)
    spec_mode: str,           # "ar" | "dflash2" | "mtp"
    step_ms: float | None = None,
    acc_len: float = 1.0,
    mtp_k: int = 0,
    ssm_dtype: str = "bf16",  # "fp32" | "fp16" | "bf16"
    ssm_mult: int = 2,        # 2 for AR/lossless-tuple/ReplaySSM, 9 (+2 scatter=11) for FI-GDN DFlash2
    kv_gather_waste_mult: float = 1.0,  # >1 when _compact_kv zero-fills full 2048 cols instead of visible pages
    ctx_len: int = 512,
):
    hw = HW[hw_key]
    blk = 8 if spec_mode == "dflash2" else (mtp_k + 1 if spec_mode == "mtp" else 1)

    if step_ms is None:
        step_ms = (conc * acc_len / tps_out) * 1000.0

    m_target = conc * blk
    experts_total = ROUTED_NVFP4_BYTES if quant == "nvfp4" else ROUTED_FP8_BYTES
    e_hit = e_eff(m_target)
    b_routed = experts_total * (e_hit / 256.0)
    b_dense = DENSE_TOTAL_BYTES

    if spec_mode == "dflash2":
        b_draft = DFLASH2_DRAFT_BYTES + DFLASH2_LMHEAD_BYTES
    elif spec_mode == "mtp":
        b_draft = mtp_k * (LMHEAD_BYTES + MTP_LAYER_DENSE_BYTES + MTP_LAYER_FP8_BYTES * (e_eff(conc) / 256.0))
    else:
        b_draft = 0.0

    elem_b = 4 if ssm_dtype == "fp32" else 2
    b_gdn_1x = conc * 30 * 32 * 128 * 128 * elem_b
    phys_ssm_mult = ssm_mult + (2 if ssm_mult == 9 else 0)
    b_gdn_phys = b_gdn_1x * phys_ssm_mult
    b_gdn_algo = b_gdn_1x * 2  # minimum algorithmic: 1 read + 1 write of committed state

    kv_b_per_tok = 10 * 2 * 2 * 256 * (0.5625 if (hw_key == "pro6000" and spec_mode == "mtp") else 2.0)
    b_kv_algo = conc * min(ctx_len, 2048) * kv_b_per_tok
    b_kv_phys = b_kv_algo * kv_gather_waste_mult

    b_step_phys = b_dense + b_routed + b_draft + b_gdn_phys + b_kv_phys
    b_step_algo = b_dense + b_routed + b_draft + b_gdn_algo + b_kv_algo

    bw_phys_gbs = (b_step_phys / (step_ms * 1e-3)) / 1e9
    bw_algo_gbs = (b_step_algo / (step_ms * 1e-3)) / 1e9

    mbu_phys_spec = bw_phys_gbs / hw["bw_spec"] * 100.0
    mbu_phys_emp  = bw_phys_gbs / hw["bw_emp"] * 100.0
    mbu_algo_spec = bw_algo_gbs / hw["bw_spec"] * 100.0
    mbu_algo_emp  = bw_algo_gbs / hw["bw_emp"] * 100.0

    exp_peak = hw["fp4_spec"] if (quant == "nvfp4" and hw_key == "b300") else (hw["bf16_spec"] if (quant == "nvfp4" and hw_key == "pro6000") else hw["fp8_spec"])
    exp_emp  = hw["fp4_emp"]  if (quant == "nvfp4" and hw_key == "b300") else (hw["bf16_emp"]  if (quant == "nvfp4" and hw_key == "pro6000") else hw["fp8_emp"])

    useful_tflops = tps_out * FLOP_TOT_PER_TOK / 1e12
    useful_mfu_bf16 = useful_tflops / hw["bf16_spec"] * 100.0
    useful_mfu_mixed = tps_out * (FLOP_BF16_PER_TOK / (hw["bf16_spec"] * 1e12) + FLOP_MOE_PER_TOK / (exp_peak * 1e12)) * 100.0
    useful_mfu_mixed_emp = tps_out * (FLOP_BF16_PER_TOK / (hw["bf16_emp"] * 1e12) + FLOP_MOE_PER_TOK / (exp_emp * 1e12)) * 100.0

    exec_tok_per_s = m_target / (step_ms * 1e-3)
    exec_bf16_flops_s = exec_tok_per_s * FLOP_BF16_PER_TOK
    if spec_mode == "dflash2":
        exec_bf16_flops_s += (conc * 8 / (step_ms * 1e-3)) * (DFLASH2_DRAFT_BYTES + DFLASH2_LMHEAD_BYTES)
    elif spec_mode == "mtp":
        exec_bf16_flops_s += (mtp_k * conc / (step_ms * 1e-3)) * (LMHEAD_BYTES + MTP_LAYER_DENSE_BYTES)
    exec_moe_flops_s = exec_tok_per_s * FLOP_MOE_PER_TOK
    exec_tflops = (exec_bf16_flops_s + exec_moe_flops_s) / 1e12
    exec_mfu_bf16 = exec_tflops / hw["bf16_spec"] * 100.0
    exec_mfu_mixed = (exec_bf16_flops_s / (hw["bf16_spec"] * 1e12) + exec_moe_flops_s / (exp_peak * 1e12)) * 100.0
    exec_mfu_mixed_emp = (exec_bf16_flops_s / (hw["bf16_emp"] * 1e12) + exec_moe_flops_s / (exp_emp * 1e12)) * 100.0

    return {
        "label": label,
        "hw": hw_key,
        "C": conc,
        "tps": round(tps_out, 1),
        "step_ms": round(step_ms, 2),
        "b_step_phys_gb": round(b_step_phys / 1e9, 2),
        "b_step_algo_gb": round(b_step_algo / 1e9, 2),
        "bw_phys_gbs": round(bw_phys_gbs, 0),
        "bw_algo_gbs": round(bw_algo_gbs, 0),
        "mbu_phys_spec_pct": round(mbu_phys_spec, 1),
        "mbu_phys_emp_pct": round(mbu_phys_emp, 1),
        "mbu_algo_spec_pct": round(mbu_algo_spec, 1),
        "mbu_algo_emp_pct": round(mbu_algo_emp, 1),
        "useful_tflops": round(useful_tflops, 1),
        "exec_tflops": round(exec_tflops, 1),
        "useful_mfu_bf16_pct": round(useful_mfu_bf16, 2),
        "useful_mfu_mixed_pct": round(useful_mfu_mixed, 2),
        "useful_mfu_mixed_emp_pct": round(useful_mfu_mixed_emp, 2),
        "exec_mfu_bf16_pct": round(exec_mfu_bf16, 2),
        "exec_mfu_mixed_pct": round(exec_mfu_mixed, 2),
        "exec_mfu_mixed_emp_pct": round(exec_mfu_mixed_emp, 2),
    }


def prefill_metrics(
    label: str,
    hw_key: str,
    quant: str,
    prompt_toks: int,
    ms: float,
    n_chunks: int = 1,
    qsa_ms: float | None = None,
    moe_ms: float | None = None,
):
    hw = HW[hw_key]
    t_s = ms / 1000.0
    tps_in = prompt_toks / t_s

    # Exact Prefill FLOPs
    bf16_linear_flops = prompt_toks * DENSE_NO_LMHEAD_BYTES  # 2 * (bytes/2) * N
    moe_linear_flops  = prompt_toks * FLOP_MOE_PER_TOK
    gdn_flops = 30 * 32 * prompt_toks * (8 * 64 * 128 + 6 * 128 * 128)
    qsa_flops = 10 * 16 * 4 * 256 * (min(prompt_toks, 2048) ** 2 / 2.0 + max(0, prompt_toks - 2048) * 2048)
    bf16_tot_flops = bf16_linear_flops + gdn_flops + qsa_flops
    tot_tflops = (bf16_tot_flops + moe_linear_flops) / t_s / 1e12

    exp_peak = hw["fp4_spec"] if (quant == "nvfp4" and hw_key == "b300") else (hw["bf16_spec"] if (quant == "nvfp4" and hw_key == "pro6000") else hw["fp8_spec"])
    exp_emp  = hw["fp4_emp"]  if (quant == "nvfp4" and hw_key == "b300") else (hw["bf16_emp"]  if (quant == "nvfp4" and hw_key == "pro6000") else hw["fp8_emp"])

    mfu_bf16_equiv = tot_tflops / hw["bf16_spec"] * 100.0
    mfu_mixed = ((bf16_tot_flops / t_s) / (hw["bf16_spec"] * 1e12) + (moe_linear_flops / t_s) / (exp_peak * 1e12)) * 100.0
    mfu_mixed_emp = ((bf16_tot_flops / t_s) / (hw["bf16_emp"] * 1e12) + (moe_linear_flops / t_s) / (exp_emp * 1e12)) * 100.0

    # Prefill MBU (both Model Weight+State algorithmic AND Total Effective incl. layer activations/HC/Norm/QSA)
    experts_total = ROUTED_NVFP4_BYTES if quant == "nvfp4" else ROUTED_FP8_BYTES
    # Per chunk: dense weights + all 256 routed experts (at chunk >= 2K, E_eff = 256.0) + lm_head once at final chunk
    b_weights_algo = (DENSE_NO_LMHEAD_BYTES + experts_total) * 1 + LMHEAD_BYTES  # minimum 1-pass model weights
    b_weights_phys = (DENSE_NO_LMHEAD_BYTES + experts_total) * n_chunks + LMHEAD_BYTES
    # KV cache write (10L x 2(K,V) x 2H x 256D x 2B) + GDN final state write (30L x 32H x 128x128 x 2B)
    b_kv_write = prompt_toks * 10 * 2 * 2 * 256 * 2.0
    b_ssm_state = 30 * 32 * 128 * 128 * 2.0 * (2 * n_chunks - 1)
    # Intermediate layer activations across 40L:
    #   - 4-stream HyperConnections hc_combine (4x2048x2B read + write ~ 32 KB/tok/sublayer x 80 = 2.56 MB/tok)
    #   - RMSNorm + QKV/MLP intermediate activations (~0.90 MB/tok)
    #   - QSA K/V streaming reads (minimum 1x KV pool read per layer = ~0.02 MB/tok, actual tile-reused higher)
    b_act_traffic = prompt_toks * 3.46e6  # ~50.2 GB @ 14,503 tokens

    b_prefill_ws_algo = b_weights_algo + b_kv_write + (30 * 32 * 128 * 128 * 2.0)
    b_prefill_ws_phys = b_weights_phys + b_kv_write + b_ssm_state
    b_prefill_tot_eff = b_prefill_ws_phys + b_act_traffic

    bw_ws_algo = (b_prefill_ws_algo / t_s) / 1e9
    bw_ws_phys = (b_prefill_ws_phys / t_s) / 1e9
    bw_tot_eff = (b_prefill_tot_eff / t_s) / 1e9

    return {
        "label": label,
        "hw": hw_key,
        "prompt_toks": prompt_toks,
        "n_chunks": n_chunks,
        "ms": round(ms, 1),
        "prefill_tps": round(tps_in, 0),
        "tot_tflops": round(tot_tflops, 1),
        "mfu_bf16_equiv_pct": round(mfu_bf16_equiv, 1),
        "mfu_mixed_spec_pct": round(mfu_mixed, 1),
        "mfu_mixed_emp_pct": round(mfu_mixed_emp, 1),
        "b_ws_algo_gb": round(b_prefill_ws_algo / 1e9, 2),
        "b_ws_phys_gb": round(b_prefill_ws_phys / 1e9, 2),
        "b_tot_eff_gb": round(b_prefill_tot_eff / 1e9, 2),
        "mbu_ws_algo_spec_pct": round(bw_ws_algo / hw["bw_spec"] * 100.0, 2),
        "mbu_ws_phys_spec_pct": round(bw_ws_phys / hw["bw_spec"] * 100.0, 2),
        "mbu_tot_eff_spec_pct": round(bw_tot_eff / hw["bw_spec"] * 100.0, 2),
        "mbu_tot_eff_emp_pct": round(bw_tot_eff / hw["bw_emp"] * 100.0, 2),
        "qsa_ms": qsa_ms,
        "qsa_mfu_pct": round((qsa_flops / (qsa_ms * 1e-3)) / (hw["bf16_spec"] * 1e12) * 100.0, 1) if qsa_ms else None,
        "moe_ms": moe_ms,
        "moe_mfu_pct": round((moe_linear_flops / (moe_ms * 1e-3)) / (exp_peak * 1e12) * 100.0, 1) if moe_ms else None,
    }


decode_rows = [
    # PRO 6000 reference
    decode_metrics("PRO6000 vLLM FP8 (exp10b) C=1",       "pro6000", "fp8",   1,    276.7, "mtp",     step_ms=8.41,  acc_len=2.33, mtp_k=2, ssm_dtype="fp16", ssm_mult=4),
    decode_metrics("PRO6000 vLLM FP8 (exp10d) C=448",     "pro6000", "fp8",   448, 10813.0,"mtp",     step_ms=73.3,  acc_len=1.77, mtp_k=1, ssm_dtype="fp16", ssm_mult=3),
    decode_metrics("PRO6000 SGLang NVFP4 (Exp2A) C=1",    "pro6000", "nvfp4", 1,    600.5, "dflash2", step_ms=9.97,  acc_len=5.99, ssm_dtype="bf16", ssm_mult=9),
    decode_metrics("PRO6000 SGLang NVFP4 (Exp2A) C=32",   "pro6000", "nvfp4", 32,  3814.7, "dflash2", step_ms=None,  acc_len=3.6,  ssm_dtype="bf16", ssm_mult=9),

    # B300 Baseline (A9: FlashInfer GDN 9x + upstream _compact_kv + chunk=8K + MR=128)
    decode_metrics("B300 Baseline (A0 AR) C=1",           "b300",    "nvfp4", 1,    335.3, "ar",      step_ms=2.98,  acc_len=1.00, ssm_dtype="fp32", ssm_mult=2),
    decode_metrics("B300 Baseline (A9) C=1",              "b300",    "nvfp4", 1,    712.7, "dflash2", step_ms=4.78,  acc_len=3.52, ssm_dtype="bf16", ssm_mult=9, kv_gather_waste_mult=3.5),
    decode_metrics("B300 Baseline (A9) C=1 Math",         "b300",    "nvfp4", 1,   1464.6, "dflash2", step_ms=4.78,  acc_len=7.00, ssm_dtype="bf16", ssm_mult=9, kv_gather_waste_mult=3.5),
    decode_metrics("B300 Baseline (A9) C=32 Wall",        "b300",    "nvfp4", 32,  5760.9, "dflash2", step_ms=13.78, acc_len=3.50, ssm_dtype="bf16", ssm_mult=9, kv_gather_waste_mult=3.5),
    decode_metrics("B300 Baseline (A9) C=128 Wall",       "b300",    "nvfp4", 128, 10430.1,"dflash2", step_ms=33.26, acc_len=3.50, ssm_dtype="bf16", ssm_mult=9, kv_gather_waste_mult=3.5),
    decode_metrics("B300 Baseline (A8/A9) C=128 Peak",    "b300",    "nvfp4", 128, 12564.9,"dflash2", step_ms=33.26, acc_len=4.08, ssm_dtype="bf16", ssm_mult=9, kv_gather_waste_mult=3.5),

    # B300 Optimized (O2 Triton Verify / O3 ReplaySSM / O3b ReplaySSM + QSA Patch + MR=256)
    decode_metrics("B300 Opt (O3b ReplaySSM) C=1",        "b300",    "nvfp4", 1,    746.7, "dflash2", step_ms=4.72,  acc_len=3.52, ssm_dtype="bf16", ssm_mult=2, kv_gather_waste_mult=1.1),
    decode_metrics("B300 Opt (O3b ReplaySSM) C=1 Math",   "b300",    "nvfp4", 1,   1434.3, "dflash2", step_ms=4.78,  acc_len=6.86, ssm_dtype="bf16", ssm_mult=2, kv_gather_waste_mult=1.1),
    decode_metrics("B300 Opt (O3b ReplaySSM) C=32 Wall",  "b300",    "nvfp4", 32,  6633.0, "dflash2", step_ms=11.40, acc_len=3.50, ssm_dtype="bf16", ssm_mult=2, kv_gather_waste_mult=1.1),
    decode_metrics("B300 Opt (O2 TritonVer) C=128 Wall",  "b300",    "nvfp4", 128, 11749.4,"dflash2", step_ms=26.50, acc_len=3.50, ssm_dtype="bf16", ssm_mult=2, kv_gather_waste_mult=1.1),
    decode_metrics("B300 Opt (O3 ReplaySSM) C=128 Wall",  "b300",    "nvfp4", 128, 13602.1,"dflash2", step_ms=22.47, acc_len=3.50, ssm_dtype="bf16", ssm_mult=2, kv_gather_waste_mult=1.1),
    decode_metrics("B300 Opt (O3b ReplaySSM) C=128 Peak", "b300",    "nvfp4", 128, 16437.6,"dflash2", step_ms=22.47, acc_len=4.03, ssm_dtype="bf16", ssm_mult=2, kv_gather_waste_mult=1.1),
    decode_metrics("B300 Opt (O3b ReplaySSM) C=256 Wall", "b300",    "nvfp4", 256, 16699.8,"dflash2", step_ms=36.85, acc_len=3.50, ssm_dtype="bf16", ssm_mult=2, kv_gather_waste_mult=1.1),
    decode_metrics("B300 Opt (O3b ReplaySSM) C=256 Peak", "b300",    "nvfp4", 256, 18206.2,"dflash2", step_ms=36.85, acc_len=4.06, ssm_dtype="bf16", ssm_mult=2, kv_gather_waste_mult=1.1),

    # B300 Native FlashInfer MegaMoE (O7: world_size=1 MoEEpMegaLayer + ReplaySSM + QSA Patch)
    decode_metrics("B300 MegaMoE (O7) C=1",                "b300",    "nvfp4", 1,    433.2, "dflash2", step_ms=None,  acc_len=3.52, ssm_dtype="bf16", ssm_mult=2, kv_gather_waste_mult=1.1),
    decode_metrics("B300 MegaMoE (O7) C=32 Wall",         "b300",    "nvfp4", 32,  5822.9, "dflash2", step_ms=None,  acc_len=3.50, ssm_dtype="bf16", ssm_mult=2, kv_gather_waste_mult=1.1),
    decode_metrics("B300 MegaMoE (O7) C=128 Wall",        "b300",    "nvfp4", 128, 12066.4,"dflash2", step_ms=None,  acc_len=3.50, ssm_dtype="bf16", ssm_mult=2, kv_gather_waste_mult=1.1),
    decode_metrics("B300 MegaMoE (O7) C=128 Peak",        "b300",    "nvfp4", 128, 16554.0,"dflash2", step_ms=None,  acc_len=4.03, ssm_dtype="bf16", ssm_mult=2, kv_gather_waste_mult=1.1),

    # B300 Hybrid Dual-Path Fused NVFP4 MoE + 16K AutoTuner (O8 / O8b Champion, MIN_TOKENS=4096)
    decode_metrics("B300 Opt (O8/O8b Hybrid) C=1",        "b300",    "nvfp4", 1,    878.8, "dflash2", step_ms=4.39,  acc_len=3.86, ssm_dtype="bf16", ssm_mult=2, kv_gather_waste_mult=1.1),
    decode_metrics("B300 Opt (O8/O8b Hybrid) C=1 Math",   "b300",    "nvfp4", 1,   1440.8, "dflash2", step_ms=4.39,  acc_len=6.33, ssm_dtype="bf16", ssm_mult=2, kv_gather_waste_mult=1.1),
    decode_metrics("B300 Opt (O8 Hybrid) C=32 Wall",      "b300",    "nvfp4", 32,  7147.5, "dflash2", step_ms=10.89, acc_len=3.50, ssm_dtype="bf16", ssm_mult=2, kv_gather_waste_mult=1.1),
    decode_metrics("B300 Opt (O8/O8b Hybrid) C=128 Wall", "b300",    "nvfp4", 128, 13574.2,"dflash2", step_ms=22.47, acc_len=3.50, ssm_dtype="bf16", ssm_mult=2, kv_gather_waste_mult=1.1),
    decode_metrics("B300 Opt (O8/O8b Hybrid) C=128 Peak", "b300",    "nvfp4", 128, 18157.5,"dflash2", step_ms=22.47, acc_len=4.08, ssm_dtype="bf16", ssm_mult=2, kv_gather_waste_mult=1.1),
    decode_metrics("B300 Opt (O8b Hybrid) C=256 Wall",    "b300",    "nvfp4", 256, 16455.7,"dflash2", step_ms=36.85, acc_len=3.50, ssm_dtype="bf16", ssm_mult=2, kv_gather_waste_mult=1.1),
    decode_metrics("B300 Opt (O8b Hybrid) C=256 Peak",    "b300",    "nvfp4", 256, 23445.0,"dflash2", step_ms=36.85, acc_len=3.62, ssm_dtype="bf16", ssm_mult=2, kv_gather_waste_mult=1.1),

    # B300 Lossless FP8 reference
    decode_metrics("B300 FP8 Lossless (B5) C=128 Peak",   "b300",    "fp8",   128, 10790.2,"dflash2", step_ms=48.4,  acc_len=4.08, ssm_dtype="bf16", ssm_mult=9, kv_gather_waste_mult=3.5),
]

prefill_rows = [
    prefill_metrics("PRO6000 FP8 91K Cold (E2E)",              "pro6000", "fp8",   91058, 11500.0, n_chunks=12),
    prefill_metrics("PRO6000 NVFP4 15.3K Cold (E2E)",          "pro6000", "nvfp4", 15260,   900.0, n_chunks=2),
    prefill_metrics("B300 Baseline (A9) 15.3K E2E TTFT",       "b300",    "nvfp4", 15260,   291.3, n_chunks=2),
    prefill_metrics("B300 MegaMoE (O7) 15.3K E2E TTFT",        "b300",    "nvfp4", 15260,   293.0, n_chunks=1),
    prefill_metrics("B300 Opt (O3/O8) 15.3K E2E TTFT",         "b300",    "nvfp4", 15260,   267.4, n_chunks=1),
    prefill_metrics("B300 Baseline (A9) 14.5K Pure GPU Busy",  "b300",    "nvfp4", 14503,   174.3, n_chunks=2, qsa_ms=48.17, moe_ms=17.13),
    prefill_metrics("B300 Opt (O3b) 14.5K Pure GPU Busy",      "b300",    "nvfp4", 14503,   154.6, n_chunks=1, qsa_ms=35.49, moe_ms=14.99),
    prefill_metrics("B300 Opt (O8 Hybrid) 14.5K Pure GPU Busy","b300",    "nvfp4", 14503,   147.3, n_chunks=1, qsa_ms=35.71, moe_ms=11.07),
    prefill_metrics("B300 FP8 (B5) 15.3K E2E TTFT",            "b300",    "fp8",   15260,   314.0, n_chunks=2),
]

print("=== END-TO-END DECODE: MBU (Algo vs Phys) & MFU (Useful vs Executed) ===")
print(f"{'Scenario':38s} {'tok/s':>7s} {'step':>6s} {'AlgoMBU':>8s} {'PhysMBU':>8s} {'uMFU(mix)':>9s} {'eMFU(mix)':>9s} {'eMFU(emp)':>9s} {'uMFU(bf16)':>10s}")
for r in decode_rows:
    print(
        f"{r['label']:38s} {r['tps']:7.1f} {r['step_ms']:6.2f} "
        f"{r['mbu_algo_spec_pct']:7.1f}% {r['mbu_phys_spec_pct']:7.1f}% "
        f"{r['useful_mfu_mixed_pct']:8.2f}% {r['exec_mfu_mixed_pct']:8.2f}% "
        f"{r['exec_mfu_mixed_emp_pct']:8.2f}% {r['useful_mfu_bf16_pct']:9.2f}%"
    )

print("\n=== END-TO-END PREFILL: MFU & MBU (Weight+State vs Total Effective HBM) ===")
print(f"{'Scenario':40s} {'ms':>7s} {'in_tps':>7s} {'MFU(mix)':>8s} {'MFU(emp)':>8s} {'MFU(bf16)':>9s} {'MBU(W+S)':>8s} {'MBU(Eff)':>8s} {'QSA_MFU':>7s} {'MoE_MFU':>7s}")
for r in prefill_rows:
    qm = f"{r['qsa_mfu_pct']:6.1f}%" if r["qsa_mfu_pct"] is not None else "      -"
    mm = f"{r['moe_mfu_pct']:6.1f}%" if r["moe_mfu_pct"] is not None else "      -"
    print(
        f"{r['label']:40s} {r['ms']:7.1f} {r['prefill_tps']:7.0f} "
        f"{r['mfu_mixed_spec_pct']:7.1f}% {r['mfu_mixed_emp_pct']:7.1f}% {r['mfu_bf16_equiv_pct']:8.1f}% "
        f"{r['mbu_ws_phys_spec_pct']:7.2f}% {r['mbu_tot_eff_spec_pct']:7.2f}% {qm} {mm}"
    )

out = {"decode": decode_rows, "prefill": prefill_rows}
out_p = ROOT / "results" / "end_to_end_mfu_mbu_summary.json"
out_p.write_text(json.dumps(out, indent=2))
print(f"\nSAVED {out_p}")
