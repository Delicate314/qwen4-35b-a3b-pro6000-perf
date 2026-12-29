#!/usr/bin/env python3
from __future__ import annotations
"""
Compute exact end-to-end MFU (%) and MBU (%) for Qwen4-35B-A3B across
RTX PRO 6000 Blackwell (SM120) and NVIDIA B300 SXM6 AC (SM103) using our
measured benchmark JSONs and nsys traces.

Definitions (transparent, zero hand-waving):
  - Active parameters per output token (excluding 20B PLE lookup table):
      * Dense BF16 backbone (excl. lm_head): 1.8082 B params (3.6164 GB)
      * lm_head BF16:                        0.5086 B params (1.0171 GB)
      * Routed MoE active (40L x top-8/256): 1.0066 B params (1.0066 GB FP8 / 0.5662 GB NVFP4)
      * Total active linear params / token:  3.3234 B params -> 6.647 GFLOP/tok
        (Dense BF16 linear = 4.6335 GFLOP/tok, Routed MoE linear = 2.0133 GFLOP/tok)
      * Plus GDN recurrence + QSA top-2048 sparse attention (included in Prefill & Decode).
  - MBU (Model Bandwidth Utilization):
      * Step MBU (Physical DRAM traffic %): Actual bytes moved per step (weights + draft + GDN SSM + QSA KV)
        divided by measured step time, expressed as % of Theoretical Bus Spec (1,792 / 8,000 GB/s)
        and % of Empirical STREAM ceiling (1,486 / 7,027 GB/s).
      * Effective Single-Token MBU (Useful BW ratio): (useful_output_tps * single_tok_active_bytes) / Bus_Spec.
        Note: Under DFlash2/MTP, Effective MBU can exceed 100% because speculative verification amortizes
        the 4.63 GB dense backbone across ~3.5-6 accepted tokens!
  - MFU (Model FLOPs Utilization):
      * Useful MFU (BF16-equiv):  (useful_output_tps * 6.647 GFLOP/tok) / Peak_BF16_Spec
      * Useful MFU (Mixed-Prec):  useful_output_tps * (4.6335/Peak_BF16 + 2.0133/Peak_Expert)
      * Executed MFU (Mixed-Prec): accounts for all verified draft tokens + draft model FLOPs actually executed by Tensor Cores.
"""
import json
import math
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
        "fp4_spec": 2000.0,
    },
    "b300": {
        "name": "NVIDIA B300 (SM103)",
        "bw_spec": 8000.0,
        "bw_emp": 7027.1,
        "bf16_spec": 2250.0,
        "bf16_emp": 1727.3,
        "fp8_spec": 4500.0,
        "fp4_spec": 6750.0,
    },
}

# Exact model constants from safetensors audit
DENSE_NO_LMHEAD_BYTES = 3.6164e9    # 1.8082B BF16 params
LMHEAD_BYTES          = 1.0171e9    # 0.5086B BF16 params
DENSE_TOTAL_BYTES     = 4.6335e9    # 2.3168B BF16 params
ROUTED_FP8_BYTES      = 32.2123e9   # 32.212B params (40L x 256E)
ROUTED_NVFP4_BYTES    = 18.1194e9   # 32.212B params * 0.5625 B/param
DFLASH2_DRAFT_BYTES   = 0.78e9      # 5L BF16 draft model + 1.017 GB lm_head shared (read again in draft!)
DFLASH2_LMHEAD_BYTES  = 1.0171e9    # Draft lm_head read once per DFlash2 step
MTP_LAYER_DENSE_BYTES = 0.1068e9
MTP_LAYER_FP8_BYTES   = 0.8053e9

FLOP_BF16_PER_TOK = 2.0 * (DENSE_TOTAL_BYTES / 2.0)       # 4.6335 GFLOP/tok
FLOP_MOE_PER_TOK  = 2.0 * (ROUTED_FP8_BYTES * 8.0 / 256.0) # 2.0133 GFLOP/tok
FLOP_TOT_PER_TOK  = FLOP_BF16_PER_TOK + FLOP_MOE_PER_TOK   # 6.6468 GFLOP/tok


def e_eff(m: int, n: int = 256, k: int = 8) -> float:
    return n * (1.0 - (1.0 - k / n) ** m)


def decode_metrics(
    label: str,
    hw_key: str,
    quant: str,          # "fp8" | "nvfp4"
    conc: int,
    tps_out: float,      # system output tok/s (steady or wall)
    spec_mode: str,      # "ar" | "dflash2" | "mtp"
    step_ms: float | None = None,
    acc_len: float = 1.0,
    mtp_k: int = 0,
    ssm_dtype: str = "bf16",  # "fp32" | "fp16" | "bf16"
    ssm_mult: int = 2,        # 2 for AR/lossless-tuple, 5 for vLLM MTP k=3, 4 for MTP k=2, 9 for SGLang FI-GDN DFlash2
    ctx_len: int = 512,
):
    hw = HW[hw_key]
    if spec_mode == "dflash2":
        blk = 8
    elif spec_mode == "mtp":
        blk = mtp_k + 1
    else:
        blk = 1

    if step_ms is None:
        # Derive effective step_ms from tps_out = conc * acc_len / (step_ms/1000)
        step_ms = (conc * acc_len / tps_out) * 1000.0

    m_target = conc * blk
    experts_total = ROUTED_NVFP4_BYTES if quant == "nvfp4" else ROUTED_FP8_BYTES
    e_hit = e_eff(m_target)
    b_routed = experts_total * (e_hit / 256.0)
    b_dense = DENSE_TOTAL_BYTES

    # Draft bytes per step
    if spec_mode == "dflash2":
        b_draft = DFLASH2_DRAFT_BYTES + DFLASH2_LMHEAD_BYTES
    elif spec_mode == "mtp":
        b_draft = mtp_k * (LMHEAD_BYTES + MTP_LAYER_DENSE_BYTES + MTP_LAYER_FP8_BYTES * (e_eff(conc) / 256.0))
    else:
        b_draft = 0.0

    # GDN SSM state bytes per step (30L x 32H x 128 x 128 x elem_bytes * ssm_mult * conc)
    # Note: for SGLang FI-GDN DFlash2 (ssm_mult=9), scatter adds +2x (read accepted + write temporal) = 11x total
    elem_b = 4 if ssm_dtype == "fp32" else 2
    b_gdn = conc * 30 * 32 * 128 * 128 * elem_b * (ssm_mult + (2 if ssm_mult == 9 else 0))

    # QSA KV cache bytes per step (10L x 2(K,V) x 2H x 256D x 2B BF16 or 0.5625B NVFP4)
    kv_b_per_tok = 10 * 2 * 2 * 256 * (0.5625 if (hw_key == "pro6000" and spec_mode == "mtp") else 2.0)
    b_kv = conc * min(ctx_len, 2048) * kv_b_per_tok

    b_step = b_dense + b_routed + b_draft + b_gdn + b_kv
    step_bw_gbs = (b_step / (step_ms * 1e-3)) / 1e9
    step_mbu_spec = step_bw_gbs / hw["bw_spec"] * 100.0
    step_mbu_emp  = step_bw_gbs / hw["bw_emp"] * 100.0

    # Useful (output-token) MFU
    exp_peak = hw["fp4_spec"] if (quant == "nvfp4" and hw_key == "b300") else (hw["bf16_spec"] if (quant == "nvfp4" and hw_key == "pro6000") else hw["fp8_spec"])
    # Note: on PRO 6000 Marlin W4A16 uses BF16 TC (500 TFLOPS); on B300 CuTe-DSL/TRTLLM uses NVFP4 TC (6750 TFLOPS)
    useful_tflops = tps_out * FLOP_TOT_PER_TOK / 1e12
    useful_mfu_bf16 = useful_tflops / hw["bf16_spec"] * 100.0
    useful_mfu_mixed = tps_out * (FLOP_BF16_PER_TOK / (hw["bf16_spec"] * 1e12) + FLOP_MOE_PER_TOK / (exp_peak * 1e12)) * 100.0

    # Executed (verified + draft) MFU
    exec_tok_per_s = m_target / (step_ms * 1e-3)
    exec_bf16_flops_s = exec_tok_per_s * FLOP_BF16_PER_TOK
    if spec_mode == "dflash2":
        exec_bf16_flops_s += (conc * 8 / (step_ms * 1e-3)) * (DFLASH2_DRAFT_BYTES + DFLASH2_LMHEAD_BYTES)
    elif spec_mode == "mtp":
        exec_bf16_flops_s += (mtp_k * conc / (step_ms * 1e-3)) * (LMHEAD_BYTES + MTP_LAYER_DENSE_BYTES)
    exec_moe_flops_s = exec_tok_per_s * FLOP_MOE_PER_TOK
    exec_mfu_mixed = (exec_bf16_flops_s / (hw["bf16_spec"] * 1e12) + exec_moe_flops_s / (exp_peak * 1e12)) * 100.0

    return {
        "label": label,
        "hw": hw_key,
        "C": conc,
        "tps": round(tps_out, 1),
        "step_ms": round(step_ms, 2),
        "b_step_gb": round(b_step / 1e9, 2),
        "bw_gbs": round(step_bw_gbs, 0),
        "mbu_spec_pct": round(step_mbu_spec, 1),
        "mbu_emp_pct": round(step_mbu_emp, 1),
        "useful_tflops": round(useful_tflops, 1),
        "useful_mfu_bf16_pct": round(useful_mfu_bf16, 2),
        "useful_mfu_mixed_pct": round(useful_mfu_mixed, 2),
        "exec_mfu_mixed_pct": round(exec_mfu_mixed, 2),
    }


def prefill_metrics(label: str, hw_key: str, quant: str, prompt_toks: int, ttft_ms: float, gpu_busy_ms: float | None = None):
    hw = HW[hw_key]
    t_s = (gpu_busy_ms or ttft_ms) / 1000.0
    tps_in = prompt_toks / t_s
    # Prefill linear FLOPs (lm_head only 1 token -> use DENSE_NO_LMHEAD_BYTES + Routed MoE)
    bf16_linear_flops = prompt_toks * DENSE_NO_LMHEAD_BYTES  # 2 * (bytes/2) * N
    moe_linear_flops  = prompt_toks * FLOP_MOE_PER_TOK
    # GDN chunked + QSA top-2048 sparse attention FLOPs
    gdn_flops = 30 * 32 * prompt_toks * (8 * 64 * 128 + 6 * 128 * 128)
    qsa_flops = 10 * 16 * 4 * 256 * (min(prompt_toks, 2048) ** 2 / 2.0 + max(0, prompt_toks - 2048) * 2048)
    bf16_tot_flops = bf16_linear_flops + gdn_flops + qsa_flops
    tot_tflops = (bf16_tot_flops + moe_linear_flops) / t_s / 1e12

    exp_peak = hw["fp4_spec"] if (quant == "nvfp4" and hw_key == "b300") else (hw["bf16_spec"] if (quant == "nvfp4" and hw_key == "pro6000") else hw["fp8_spec"])
    mfu_bf16_equiv = tot_tflops / hw["bf16_spec"] * 100.0
    mfu_mixed = ((bf16_tot_flops / t_s) / (hw["bf16_spec"] * 1e12) + (moe_linear_flops / t_s) / (exp_peak * 1e12)) * 100.0
    mfu_mixed_emp = ((bf16_tot_flops / t_s) / (hw["bf16_emp"] * 1e12) + (moe_linear_flops / t_s) / ((5186.7 if exp_peak == 6750 else 3359.0 if exp_peak == 4500 else hw["bf16_emp"]) * 1e12)) * 100.0
    return {
        "label": label,
        "prompt_toks": prompt_toks,
        "ms": round(t_s * 1000.0, 1),
        "prefill_tps": round(tps_in, 0),
        "tot_tflops": round(tot_tflops, 1),
        "mfu_bf16_equiv_pct": round(mfu_bf16_equiv, 1),
        "mfu_mixed_spec_pct": round(mfu_mixed, 1),
        "mfu_mixed_emp_pct": round(mfu_mixed_emp, 1),
    }


rows = [
    # PRO 6000 Decode
    decode_metrics("PRO6000 vLLM FP8 (exp10b) C=1",    "pro6000", "fp8",   1,    276.7, "mtp",     step_ms=8.41,  acc_len=2.33, mtp_k=2, ssm_dtype="fp16", ssm_mult=4),
    decode_metrics("PRO6000 vLLM FP8 (exp10a) C=64",   "pro6000", "fp8",   64,  4410.0, "mtp",     step_ms=32.45, acc_len=2.24, mtp_k=2, ssm_dtype="fp16", ssm_mult=4),
    decode_metrics("PRO6000 vLLM FP8 (exp10d) C=448",  "pro6000", "fp8",   448, 10813.0,"mtp",     step_ms=73.3,  acc_len=1.77, mtp_k=1, ssm_dtype="fp16", ssm_mult=3),
    decode_metrics("PRO6000 SGLang FP8 (sgl12) C=1",   "pro6000", "fp8",   1,    419.0, "dflash2", step_ms=11.73, acc_len=4.91, ssm_dtype="fp32", ssm_mult=2),
    decode_metrics("PRO6000 SGLang NVFP4 (Exp2A) C=1", "pro6000", "nvfp4", 1,    600.5, "dflash2", step_ms=9.97,  acc_len=5.99, ssm_dtype="bf16", ssm_mult=9),
    decode_metrics("PRO6000 SGLang NVFP4 (Exp2A) C=32","pro6000", "nvfp4", 32,  3814.7, "dflash2", step_ms=None,  acc_len=3.6,  ssm_dtype="bf16", ssm_mult=9),

    # B300 Decode
    decode_metrics("B300 NVFP4 AR Base (A0) C=1",      "b300",    "nvfp4", 1,    335.3, "ar",      step_ms=2.98,  acc_len=1.0,  ssm_dtype="fp32", ssm_mult=2),
    decode_metrics("B300 NVFP4 Champ (A9) C=1",        "b300",    "nvfp4", 1,    712.7, "dflash2", step_ms=4.78,  acc_len=3.52, ssm_dtype="bf16", ssm_mult=9),
    decode_metrics("B300 NVFP4 Champ (A9) C=1 Math",   "b300",    "nvfp4", 1,   1464.6, "dflash2", step_ms=4.78,  acc_len=7.00, ssm_dtype="bf16", ssm_mult=9),
    decode_metrics("B300 NVFP4 Champ (A9) C=32",       "b300",    "nvfp4", 32,  5760.9, "dflash2", step_ms=13.78, acc_len=3.5,  ssm_dtype="bf16", ssm_mult=9),
    decode_metrics("B300 NVFP4 Champ (A9) C=128 Wall", "b300",    "nvfp4", 128, 10430.1,"dflash2", step_ms=33.26, acc_len=3.5,  ssm_dtype="bf16", ssm_mult=9),
    decode_metrics("B300 NVFP4 Champ (A8) C=128 Peak", "b300",    "nvfp4", 128, 12564.9,"dflash2", step_ms=33.26, acc_len=4.08, ssm_dtype="bf16", ssm_mult=9),
    decode_metrics("B300 FP8 Lossless (B5) C=1",       "b300",    "fp8",   1,    597.2, "dflash2", step_ms=5.52,  acc_len=3.30, ssm_dtype="bf16", ssm_mult=9),
    decode_metrics("B300 FP8 Lossless (B5) C=128 Peak","b300",    "fp8",   128, 10790.2,"dflash2", step_ms=48.4,  acc_len=4.08, ssm_dtype="bf16", ssm_mult=9),
]

print("=== END-TO-END DECODE MBU & MFU ===")
print(f"{'Scenario':36s} {'tok/s':>7s} {'step':>6s} {'GB/st':>6s} {'BW':>5s} {'MBU%spec':>8s} {'MBU%emp':>8s} {'uMFU(mix)':>9s} {'eMFU(mix)':>9s} {'uMFU(bf16)':>10s}")
for r in rows:
    print(
        f"{r['label']:36s} {r['tps']:7.1f} {r['step_ms']:6.2f} {r['b_step_gb']:6.2f} "
        f"{r['bw_gbs']:5.0f} {r['mbu_spec_pct']:7.1f}% {r['mbu_emp_pct']:7.1f}% "
        f"{r['useful_mfu_mixed_pct']:8.2f}% {r['exec_mfu_mixed_pct']:8.2f}% {r['useful_mfu_bf16_pct']:9.2f}%"
    )

p_rows = [
    prefill_metrics("PRO6000 FP8 91K Cold Prefill (E2E)", "pro6000", "fp8",   91058, 11500.0),
    prefill_metrics("PRO6000 NVFP4 15.3K Cold (VM ~900ms)","pro6000","nvfp4", 15260,   900.0),
    prefill_metrics("B300 NVFP4 A9 15.3K Cold (E2E TTFT)","b300",   "nvfp4", 15260,   291.3),
    prefill_metrics("B300 NVFP4 A9 14.5K (nsys GPU busy)","b300",   "nvfp4", 14503,   183.9),
    prefill_metrics("B300 FP8 B5 15.3K Cold (E2E TTFT)",  "b300",   "fp8",   15260,   314.0),
]

print("\n=== END-TO-END PREFILL MFU ===")
print(f"{'Scenario':38s} {'tok':>6s} {'ms':>7s} {'in_tps':>7s} {'TFLOPS':>7s} {'MFU(mix-spec)':>13s} {'MFU(mix-emp)':>12s} {'MFU(bf16-eq)':>12s}")
for r in p_rows:
    print(
        f"{r['label']:38s} {r['prompt_toks']:6d} {r['ms']:7.1f} {r['prefill_tps']:7.0f} "
        f"{r['tot_tflops']:7.1f} {r['mfu_mixed_spec_pct']:12.1f}% {r['mfu_mixed_emp_pct']:11.1f}% {r['mfu_bf16_equiv_pct']:11.1f}%"
    )

out = {"decode": rows, "prefill": p_rows}
out_p = ROOT / "results" / "end_to_end_mfu_mbu_summary.json"
out_p.write_text(json.dumps(out, indent=2))
print(f"\nSAVED {out_p}")