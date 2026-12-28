#!/usr/bin/env python3
"""
Exact per-operator Roofline microbenchmark on NVIDIA B300 SXM6 AC (SM103)
for Qwen4-35B-A3B shapes across Decode (M=1..1024) and Prefill (M=4096, 8192).
Flushes L2 cache (256 MB scratch buffer) before every timed kernel when measuring
cold DRAM bandwidth, and also reports warm-L2 timing for small-M shapes.
"""
import json
import os
import time
import torch
import flashinfer

torch.manual_seed(0)
device = torch.device("cuda:0")
props = torch.cuda.get_device_properties(0)

# Hardware spec ceilings for NVIDIA B300 SXM6 AC (148 SMs, 8.0 TB/s HBM3e)
SPEC_BW_GBS = 8000.0
# Per-GPU dense (without 2:4 sparsity) Tensor Core specs for HGX B300 AC (1100W):
# BF16: 2,250 TFLOPS (at 1.85 GHz nominal; 2,464 at 2.032 GHz max boost)
# FP8:  4,500 TFLOPS (2x BF16)
# FP4:  6,750 - 7,500 TFLOPS? Let's measure empirical 16384^3 FP4 peak directly!
SPEC_BF16_TFLOPS = 2250.0
SPEC_FP8_TFLOPS = 4500.0

L2_FLUSH = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.float32, device=device)


def flush_l2():
    L2_FLUSH.zero_()


def bench_cuda(fn, warmup=10, iters=40, cold_l2=True):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(iters):
        if cold_l2:
            flush_l2()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times_ms.append(s.elapsed_time(e))
    times_ms.sort()
    # Trimmed median
    mid = times_ms[len(times_ms) // 4 : 3 * len(times_ms) // 4]
    return sum(mid) / len(mid)


def measure_peaks():
    res = {}
    # 1. STREAM Copy / Add (2 GiB tensors -> 4 GiB / 6 GiB total traffic)
    n = 512 * 1024 * 1024  # 2 GiB fp32
    a = torch.randn(n, dtype=torch.float32, device=device)
    b = torch.randn(n, dtype=torch.float32, device=device)
    c = torch.empty_like(a)
    t_copy = bench_cuda(lambda: c.copy_(a), warmup=5, iters=20, cold_l2=False)
    t_add = bench_cuda(lambda: torch.add(a, b, out=c), warmup=5, iters=20, cold_l2=False)
    res["stream_copy_gbs"] = round((2 * a.numel() * 4) / (t_copy * 1e6), 1)
    res["stream_add_gbs"] = round((3 * a.numel() * 4) / (t_add * 1e6), 1)
    del a, b, c
    torch.cuda.empty_cache()

    # 2. Peak Dense GEMM (8192^3 and 16384^3) in BF16, FP8, NVFP4
    for dim in [8192, 16384]:
        flops = 2.0 * dim * dim * dim
        # BF16
        A = torch.randn((dim, dim), dtype=torch.bfloat16, device=device)
        B = torch.randn((dim, dim), dtype=torch.bfloat16, device=device)
        t_bf16 = bench_cuda(lambda: torch.mm(A, B), warmup=5, iters=15, cold_l2=False)
        res[f"bf16_{dim}_tflops"] = round(flops / (t_bf16 * 1e9), 1)
        del A, B

        # FP8
        Af = torch.randn((dim, dim), dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
        Bf = torch.randn((dim, dim), dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn).t()
        sa = torch.ones(1, dtype=torch.float32, device=device)
        sb = torch.ones(1, dtype=torch.float32, device=device)
        t_fp8 = bench_cuda(lambda: torch._scaled_mm(Af, Bf, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16), warmup=5, iters=15, cold_l2=False)
        res[f"fp8_{dim}_tflops"] = round(flops / (t_fp8 * 1e9), 1)
        del Af, Bf

        # NVFP4 via flashinfer.mm_fp4
        try:
            A_bf = torch.randn((dim, dim), dtype=torch.bfloat16, device=device)
            B_bf = torch.randn((dim, dim), dtype=torch.bfloat16, device=device)
            gs = torch.tensor([1.0], dtype=torch.float32, device=device)
            a_fp4, a_sf = flashinfer.nvfp4_quantize(A_bf, gs)
            b_fp4, b_sf = flashinfer.nvfp4_quantize(B_bf, gs)
            alpha = torch.tensor([1.0], dtype=torch.float32, device=device)
            for bk in ["trtllm", "cutlass", "cute-dsl"]:
                try:
                    t_fp4 = bench_cuda(
                        lambda bk=bk: flashinfer.mm_fp4(a_fp4, b_fp4.t(), a_sf, b_sf, alpha, torch.bfloat16, backend=bk),
                        warmup=5, iters=15, cold_l2=False,
                    )
                    res[f"nvfp4_{dim}_{bk}_tflops"] = round(flops / (t_fp4 * 1e9), 1)
                except Exception as e:
                    res[f"nvfp4_{dim}_{bk}_err"] = str(e)[:120]
            del A_bf, B_bf, a_fp4, a_sf, b_fp4, b_sf
        except Exception as e:
            res[f"nvfp4_{dim}_err"] = str(e)[:120]
        torch.cuda.empty_cache()

    return res


def measure_qwen4_dense_bf16():
    shapes = {
        "lm_head":        (248320, 2048),
        "gdn_qkvz":       (12288,  2048),
        "qsa_qkv":        (8192,   2048),
        "attn_out":       (2048,   4096),
        "shared_gate_up": (3072,   2048),
        "shared_down":    (2048,   1536),
    }
    ms = [1, 8, 64, 256, 1024, 4096, 8192]
    out = {}
    for name, (N, K) in shapes.items():
        W = torch.randn((N, K), dtype=torch.bfloat16, device=device)
        Wt = W.t()
        out[name] = {}
        for M in ms:
            if name == "lm_head" and M > 1024:
                continue  # lm_head only runs on last token in prefill (M=1..C)
            X = torch.randn((M, K), dtype=torch.bfloat16, device=device)
            t_cold_ms = bench_cuda(lambda: torch.mm(X, Wt), warmup=6, iters=25, cold_l2=True)
            t_warm_ms = bench_cuda(lambda: torch.mm(X, Wt), warmup=6, iters=25, cold_l2=False)
            bytes_rw = (M * K + N * K + M * N) * 2
            flops = 2.0 * M * N * K
            ai = flops / bytes_rw
            bw_cold = bytes_rw / (t_cold_ms * 1e6)  # GB/s
            tflops_cold = flops / (t_cold_ms * 1e9)
            tflops_warm = flops / (t_warm_ms * 1e9)
            out[name][str(M)] = {
                "cold_us": round(t_cold_ms * 1000.0, 2),
                "warm_us": round(t_warm_ms * 1000.0, 2),
                "ai_flop_per_byte": round(ai, 1),
                "cold_bw_gbs": round(bw_cold, 1),
                "cold_bw_pct_8tb": round(bw_cold / SPEC_BW_GBS * 100.0, 1),
                "cold_tflops": round(tflops_cold, 1),
                "warm_tflops": round(tflops_warm, 1),
                "mfu_pct_2250": round(tflops_warm / SPEC_BF16_TFLOPS * 100.0, 1),
            }
            del X
        del W, Wt
        torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    print("=== Measuring B300 Peaks (STREAM + BF16/FP8/NVFP4 GEMM) ===", flush=True)
    peaks = measure_peaks()
    print(json.dumps(peaks, indent=2), flush=True)

    print("=== Measuring Qwen4 Dense BF16 Projections (Cold L2 & Warm L2) ===", flush=True)
    dense = measure_qwen4_dense_bf16()
    for name, rows in dense.items():
        print(f"\n[{name}]", flush=True)
        for m, r in rows.items():
            print(
                f"  M={int(m):4d} AI={r['ai_flop_per_byte']:6.1f} | "
                f"cold={r['cold_us']:7.1f}us warm={r['warm_us']:7.1f}us | "
                f"BW={r['cold_bw_gbs']:6.1f} GB/s ({r['cold_bw_pct_8tb']:4.1f}% of 8TB/s) | "
                f"TFLOPS={r['warm_tflops']:6.1f} (MFU={r['mfu_pct_2250']:4.1f}% of 2250)",
                flush=True,
            )

    out_path = "/root/xxsyang/qwen4_b300_perf/results/b300_ops_roofline.json"
    with open(out_path, "w") as f:
        json.dump({"device": str(props), "peaks": peaks, "dense_bf16": dense}, f, indent=2)
    print(f"\nSAVED {out_path}", flush=True)
