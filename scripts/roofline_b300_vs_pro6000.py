#!/usr/bin/env python3
"""
Side-by-side Roofline Model: NVIDIA RTX PRO 6000 Blackwell (SM120) vs NVIDIA B300 SXM6 AC (SM103)
for Qwen4-35B-A3B (FP8 & NVFP4, AR vs DFlash2 block_size=8).
"""
import json

HW = {
    "pro6000_sm120": {
        "name": "RTX PRO 6000 Blackwell (SM120)",
        "vram_gb": 101.97,
        "sm_count": 188,
        "bw_emp_gbs": 1486.39,
        "bf16_tflops": 425.77,
        "fp8_tflops": 830.31,
        "fp4_tflops": 1660.0,  # ~2x FP8 theoretical
    },
    "b300_sm103": {
        "name": "NVIDIA B300 SXM6 AC (SM103)",
        "vram_gb": 287.42,
        "sm_count": 148,
        "bw_emp_gbs": 7027.11,
        "bf16_tflops": 1745.44,
        "fp8_tflops": 3117.80,
        "fp4_tflops": 6235.0,  # ~2x FP8 tcgen05 dense
    },
}

DENSE_BF16_BYTES = 4.6335e9       # Unquantized BF16 backbone (GDN 30L + QSA 10L + lm_head + shared + HC)
ROUTED_FP8_BYTES = 32.2123e9      # 40L x 256E x 3 x 512 x 2048 x 1B
ROUTED_NVFP4_BYTES = 18.1194e9    # 40L x 256E x 3 x 512 x 2048 x 0.5625B (4-bit + FP8 scale/16)
DFLASH2_DRAFT_BYTES = 0.78e9      # 5-layer BF16 DFlash2 draft model
GDN_SSM_FP32_RW = 0.1258e9        # per req R+W
GDN_SSM_BF16_RW = 0.0629e9        # per req R+W


def expected_unique_experts(m: int, n_exp: int = 256, topk: int = 8) -> float:
    return n_exp * (1.0 - (1.0 - topk / n_exp) ** m)


def analyze(hw_key: str, quant: str, concurrency: int, dflash_block: int = 8, acc_len: float = 4.2, ssm_bf16: bool = True):
    hw = HW[hw_key]
    m_target = concurrency * dflash_block
    e_eff = expected_unique_experts(m_target)
    routed_total = ROUTED_NVFP4_BYTES if quant == "nvfp4" else ROUTED_FP8_BYTES
    b_routed = routed_total * (e_eff / 256.0)
    b_ssm = concurrency * (GDN_SSM_BF16_RW if ssm_bf16 else GDN_SSM_FP32_RW)
    b_draft = DFLASH2_DRAFT_BYTES if dflash_block > 1 else 0.0
    total_bytes = DENSE_BF16_BYTES + b_routed + b_ssm + b_draft

    flops_bf16 = m_target * DENSE_BF16_BYTES + (concurrency * dflash_block * DFLASH2_DRAFT_BYTES if dflash_block > 1 else 0.0)
    flops_moe = 2.0 * m_target * (8.0 / 256.0) * ROUTED_FP8_BYTES  # same MAC count regardless of weight bitwidth
    moe_tflops_cap = hw["fp4_tflops"] if quant == "nvfp4" else hw["fp8_tflops"]

    t_mem_ms = (total_bytes / (hw["bw_emp_gbs"] * 1e9)) * 1000.0
    t_comp_ms = (flops_bf16 / (hw["bf16_tflops"] * 1e12) + flops_moe / (moe_tflops_cap * 1e12)) * 1000.0
    t_roof_ms = max(t_mem_ms, t_comp_ms)
    toks_emitted = concurrency * (acc_len if dflash_block > 1 else 1.0)
    return {
        "hw": hw_key,
        "quant": quant,
        "C": concurrency,
        "block": dflash_block,
        "e_eff": round(e_eff, 1),
        "bytes_gb": round(total_bytes / 1e9, 2),
        "t_mem_ms": round(t_mem_ms, 2),
        "t_comp_ms": round(t_comp_ms, 2),
        "t_roof_ms": round(t_roof_ms, 2),
        "bound": "COMP" if t_comp_ms > t_mem_ms else "MEM",
        "roof_tps": round(toks_emitted / (t_roof_ms / 1000.0), 1),
    }


if __name__ == "__main__":
    print(f"{'HW':15s} {'Quant':6s} {'C':>3s} {'Blk':>3s} {'E_eff':>5s} {'GB/step':>7s} {'t_mem':>6s} {'t_cmp':>6s} {'Bnd':>4s} {'Roof tok/s':>10s}")
    for hw_key in ["pro6000_sm120", "b300_sm103"]:
        for quant in ["fp8", "nvfp4"]:
            for c, blk, al in [(1, 1, 1.0), (1, 8, 4.2), (32, 8, 4.0), (64, 8, 4.0), (128, 8, 4.0)]:
                r = analyze(hw_key, quant, c, blk, al)
                print(
                    f"{r['hw']:15s} {r['quant']:6s} {r['C']:3d} {r['block']:3d} "
                    f"{r['e_eff']:5.1f} {r['bytes_gb']:7.2f} {r['t_mem_ms']:6.2f} "
                    f"{r['t_comp_ms']:6.2f} {r['bound']:>4s} {r['roof_tps']:10.1f}"
                )
        print("-" * 80)
