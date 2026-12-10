#!/usr/bin/env python3
"""
Exact Roofline Analytical Model for Qwen4-35B-A3B-FP8-Abliterated on
NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120, 96GB GDDR7).
Uses exact safetensors parameter/byte counts and empirically measured hardware ceilings.
"""
import json
import math
import os

# Hardware specs (measured in hw_microbench.json + architectural spec)
HW = {
    "name": "NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120)",
    "bw_theoretical_gbs": 1792.0,    # 512-bit GDDR7 @ 28 Gbps
    "bw_empirical_gbs": 1486.39,     # Measured 2 GiB STREAM Add
    "bw_lmhead_gbs": 1522.5,         # Measured lm_head BF16 GEMM BW
    "bf16_tflops_emp": 425.77,       # Measured 8192^3 BF16 GEMM
    "fp8_tflops_emp": 830.31,        # Measured 8192^3 FP8 GEMM
}

# Exact model byte/param counts from safetensors inspection
MODEL = {
    "dense_backbone_bf16_bytes": (
        2.0231e9   # linear_attn_gdn (30L)
        + 1.0171e9 # lm_head
        + 0.6860e9 # hyper_connection (40L + mixer)
        + 0.5453e9 # qsa_self_attn (10L)
        + 0.2518e9 # shared_expert (40L)
        + 0.0421e9 # ple_other
        + 0.0419e9 # moe_router (40L)
        + 0.0262e9 # qsa_indexer (10L)
    ),  # = 4.6335 GB
    "routed_experts_fp8_bytes": 32.2123e9,  # 40L x 256E x 3 x 512 x 2048 x 1B
    "num_experts": 256,
    "topk": 8,
    "mtp_lm_head_bf16_bytes": 1.0171e9,
    "mtp_dense_bf16_bytes": 0.1068e9,
    "mtp_routed_fp8_bytes": 0.8053e9,       # 1L x 256E x 3 x 512 x 2048 x 1B
    # Per-request GDN SSM state (30L x 32 heads x 128 x 128 x 4B FP32) R+W = 2x
    "gdn_ssm_state_rw_bytes_per_req": 30 * 32 * 128 * 128 * 4 * 2,  # 125.83 MB
    "gdn_conv_state_rw_bytes_per_req": 30 * 8192 * 3 * 2 * 2,       # 2.95 MB
    # Per-request QSA NVFP4 KV cache read (10L x 2(K,V) x 2 kv_heads x 256 dim x 0.5625 B/elem)
    "qsa_kv_nvfp4_bytes_per_tok": 10 * 2 * 2 * 256 * 0.5625,        # 5760 B/tok
    # Indexer FP8 compressed+raw keys per tok (10L x 1 head x 128 dim x 1B)
    "qsa_idx_fp8_bytes_per_tok": 10 * 1 * 128 * 1.25,               # 1600 B/tok
}


def expected_unique_experts(num_tokens: int, num_experts: int = 256, topk: int = 8) -> float:
    """Coupon-collector expectation assuming uniform independent routing (upper bound on unique experts)."""
    return num_experts * (1.0 - (1.0 - topk / num_experts) ** num_tokens)


def roofline_step(
    concurrency: int,
    k_spec: int = 3,
    acc_len: float = 2.65,
    context_len: int = 512,
    expert_corr_factor: float = 1.0,
) -> dict:
    """
    Compute memory traffic, FLOPs, and Roofline limits for one decode+verify+draft step.
    expert_corr_factor <= 1.0 models intra-sequence routing correlation for small M.
    """
    m_target = concurrency * (k_spec + 1)

    # 1. Target forward memory bytes
    b_dense = MODEL["dense_backbone_bf16_bytes"]
    e_eff_target = min(
        MODEL["num_experts"],
        max(MODEL["topk"], expected_unique_experts(m_target) * expert_corr_factor),
    )
    b_routed_target = MODEL["routed_experts_fp8_bytes"] * (e_eff_target / MODEL["num_experts"])

    # GDN SSM state read+write (with MTP, state read once, updated k+1 times in SRAM, written back once)
    b_gdn_state = concurrency * (MODEL["gdn_ssm_state_rw_bytes_per_req"] + MODEL["gdn_conv_state_rw_bytes_per_req"])
    # QSA KV cache + indexer read
    eff_ctx = min(context_len, 2048)
    b_qsa_kv = concurrency * (eff_ctx * MODEL["qsa_kv_nvfp4_bytes_per_tok"] + context_len * MODEL["qsa_idx_fp8_bytes_per_tok"])

    # 2. MTP Draft forward memory bytes (k_spec iterations, each batch=concurrency)
    if k_spec > 0:
        e_eff_mtp = expected_unique_experts(concurrency)
        b_mtp_per_iter = (
            MODEL["mtp_lm_head_bf16_bytes"]
            + MODEL["mtp_dense_bf16_bytes"]
            + MODEL["mtp_routed_fp8_bytes"] * (e_eff_mtp / MODEL["num_experts"])
            + concurrency * (eff_ctx * MODEL["qsa_kv_nvfp4_bytes_per_tok"] / 10.0)
        )
        b_mtp = k_spec * b_mtp_per_iter
    else:
        b_mtp = 0.0

    total_bytes = b_dense + b_routed_target + b_gdn_state + b_qsa_kv + b_mtp

    # 3. FLOPs per step
    # BF16 dense linear FLOPs: 2 * M * params (params = bytes/2)
    flops_bf16_target = m_target * MODEL["dense_backbone_bf16_bytes"]  # 2 * M * (bytes/2) = M * bytes
    # GDN recurrent update FLOPs: 30L * 32H * 128*128 * 4 ops/step * m_target
    flops_gdn_recur = m_target * (30 * 32 * 128 * 128 * 4)
    # QSA attention FLOPs: 10L * 2 * 16H * 256D * eff_ctx * m_target * 2
    flops_qsa_attn = m_target * (10 * 2 * 16 * 256 * eff_ctx * 2)
    # FP8 routed experts FLOPs: 2 * M * 8 * (3 * 512 * 2048 * 40)
    flops_fp8_target = 2.0 * m_target * (MODEL["topk"] / MODEL["num_experts"]) * MODEL["routed_experts_fp8_bytes"]

    if k_spec > 0:
        flops_bf16_mtp = k_spec * concurrency * (MODEL["mtp_lm_head_bf16_bytes"] + MODEL["mtp_dense_bf16_bytes"])
        flops_fp8_mtp = k_spec * 2.0 * concurrency * (MODEL["topk"] / MODEL["num_experts"]) * MODEL["mtp_routed_fp8_bytes"]
    else:
        flops_bf16_mtp = 0.0
        flops_fp8_mtp = 0.0

    total_bf16_flops = flops_bf16_target + flops_gdn_recur + flops_qsa_attn + flops_bf16_mtp
    total_fp8_flops = flops_fp8_target + flops_fp8_mtp
    total_flops = total_bf16_flops + total_fp8_flops

    # Roofline times (ms)
    t_mem_emp_ms = (total_bytes / (HW["bw_empirical_gbs"] * 1e9)) * 1000.0
    t_mem_theo_ms = (total_bytes / (HW["bw_theoretical_gbs"] * 1e9)) * 1000.0
    t_comp_emp_ms = (
        total_bf16_flops / (HW["bf16_tflops_emp"] * 1e12)
        + total_fp8_flops / (HW["fp8_tflops_emp"] * 1e12)
    ) * 1000.0
    t_roof_emp_ms = max(t_mem_emp_ms, t_comp_emp_ms)
    t_roof_theo_ms = max(t_mem_theo_ms, t_comp_emp_ms)

    tokens_emitted = concurrency * (acc_len if k_spec > 0 else 1.0)
    tps_roof_emp = tokens_emitted / (t_roof_emp_ms / 1000.0)
    tps_roof_theo = tokens_emitted / (t_roof_theo_ms / 1000.0)

    return {
        "concurrency": concurrency,
        "k_spec": k_spec,
        "acc_len": acc_len if k_spec > 0 else 1.0,
        "m_target": m_target,
        "e_eff_target": round(e_eff_target, 1),
        "bytes_gb": {
            "dense_bf16": round(b_dense / 1e9, 3),
            "routed_fp8": round(b_routed_target / 1e9, 3),
            "gdn_state_rw": round(b_gdn_state / 1e9, 3),
            "qsa_kv_idx": round(b_qsa_kv / 1e9, 3),
            "mtp_draft": round(b_mtp / 1e9, 3),
            "total": round(total_bytes / 1e9, 3),
        },
        "tflops_per_step": {
            "bf16": round(total_bf16_flops / 1e12, 4),
            "fp8": round(total_fp8_flops / 1e12, 4),
            "total": round(total_flops / 1e12, 4),
        },
        "arithmetic_intensity_flop_per_byte": round(total_flops / total_bytes, 2),
        "t_mem_emp_ms": round(t_mem_emp_ms, 3),
        "t_mem_theo_ms": round(t_mem_theo_ms, 3),
        "t_comp_emp_ms": round(t_comp_emp_ms, 3),
        "t_roof_emp_ms": round(t_roof_emp_ms, 3),
        "bound": "COMPUTE" if t_comp_emp_ms > t_mem_emp_ms else "MEMORY",
        "roofline_tps_emp": round(tps_roof_emp, 1),
        "roofline_tps_theo": round(tps_roof_theo, 1),
    }


def main():
    base_path = os.path.join(os.path.dirname(__file__), "..", "results", "exp00_baseline.json")
    baseline = {}
    if os.path.exists(base_path):
        with open(base_path) as f:
            baseline = json.load(f)

    out = {"hardware": HW, "concurrency_sweep_k3": [], "mtp_k_sweep_c1": [], "mtp_k_sweep_c96": []}

    print("=== ROOFLINE ANALYSIS: Qwen4-35B-A3B-FP8 (MTP k=3, context=512) ===")
    print(f"{'C':>4} | {'Bytes/st':>8} | {'GDN_st':>6} | {'AI':>6} | {'T_mem':>7} | {'T_cmp':>7} | {'Bound':>6} | {'Roof(emp)':>9} | {'Meas_agg':>8} | {'MBU%':>5} | {'MFU%':>5}")
    print("-" * 105)
    for c in [1, 8, 32, 64, 96, 128, 256]:
        run_key = "C1_temp0" if c == 1 else f"C{c}"
        meas_run = baseline.get("runs", {}).get(run_key, {})
        acc = meas_run.get("spec_metrics", {}).get("mean_acceptance_length", 2.63)
        r = roofline_step(c, k_spec=3, acc_len=acc, context_len=512)
        meas_tps = meas_run.get("per_req_decode_tps_avg") if c == 1 else meas_run.get("agg_output_tps")
        # Compute achieved MBU% and MFU% against empirical hardware ceilings
        if meas_tps:
            # Effective step time implied by throughput
            eff_step_ms = (c * acc) / meas_tps * 1000.0
            if c == 1 and meas_run.get("avg_step_ms"):
                eff_step_ms = meas_run["avg_step_ms"]
            mbu_emp = (r["t_mem_emp_ms"] / eff_step_ms) * 100.0
            mfu_emp = (r["t_comp_emp_ms"] / eff_step_ms) * 100.0
            r["measured_tps"] = meas_tps
            r["measured_eff_step_ms"] = round(eff_step_ms, 3)
            r["mbu_vs_emp_pct"] = round(mbu_emp, 1)
            r["mbu_vs_theo_pct"] = round((r["t_mem_theo_ms"] / eff_step_ms) * 100.0, 1)
            r["mfu_vs_emp_pct"] = round(mfu_emp, 1)
        else:
            mbu_emp = mfu_emp = 0.0
        out["concurrency_sweep_k3"].append(r)
        print(
            f"{c:4d} | {r['bytes_gb']['total']:6.2f}GB | {r['bytes_gb']['gdn_state_rw']:5.2f}G | "
            f"{r['arithmetic_intensity_flop_per_byte']:6.1f} | {r['t_mem_emp_ms']:5.2f}ms | {r['t_comp_emp_ms']:5.2f}ms | "
            f"{r['bound']:>6} | {r['roofline_tps_emp']:7.1f}/s | {meas_tps or 0:6.1f}/s | {mbu_emp:4.1f}% | {mfu_emp:4.1f}%"
        )

    # MTP k sweep at C=1 (using empirical geometric decay from per_pos: 0.77, 0.54, 0.38 -> ~0.7x decay)
    print("\n=== ROOFLINE MTP k SWEEP (C=1 vs C=96) ===")
    est_acc = {0: 1.0, 1: 1.77, 2: 2.31, 3: 2.69, 4: 2.95, 5: 3.13}
    for k in range(6):
        r1 = roofline_step(1, k_spec=k, acc_len=est_acc[k])
        r96 = roofline_step(96, k_spec=k, acc_len=est_acc[k])
        out["mtp_k_sweep_c1"].append(r1)
        out["mtp_k_sweep_c96"].append(r96)
        print(
            f"k={k} (acc={est_acc[k]:.2f}) | C=1: {r1['bytes_gb']['total']:5.2f}GB, T_roof={r1['t_roof_emp_ms']:5.2f}ms -> {r1['roofline_tps_emp']:5.1f} tok/s | "
            f"C=96: {r96['bytes_gb']['total']:5.2f}GB, T_roof={r96['t_roof_emp_ms']:5.2f}ms ({r96['bound']}) -> {r96['roofline_tps_emp']:6.1f} tok/s"
        )

    out_path = os.path.join(os.path.dirname(__file__), "..", "results", "roofline_analysis.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
