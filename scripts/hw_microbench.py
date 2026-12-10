#!/usr/bin/env python3
"""
Empirical hardware microbenchmarks for NVIDIA RTX PRO 6000 Blackwell (SM120, 96GB GDDR7).
Measures:
  1. Device GDDR7 STREAM Copy / Triad bandwidth (GB/s)
  2. PCIe H2D / D2H pinned transfer bandwidth (GB/s)
  3. Random 128-byte row gather: GPU VRAM vs Pinned Host UVA (simulating Qwen4 PLE lookup!)
  4. BF16 & FP8 GEMM peak TFLOPS via torch / cublas
  5. Skinny BF16 GEMM (M=1,4,16,64,128,384) for Qwen4-35B-A3B exact shapes (lm_head, qkvz, out_proj)
"""
import json
import os
import time
import torch
import triton
import triton.language as tl


def bench_cuda(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters  # ms


@triton.jit
def _gather_128b_kernel(weight_ptr, ids_ptr, out_ptr, row_bytes, BLOCK_D: tl.constexpr):
    row_id = tl.program_id(0).to(tl.int64)
    idx = tl.load(ids_ptr + row_id).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < row_bytes
    vals = tl.load(weight_ptr + idx * row_bytes + offs, mask=mask)
    tl.store(out_ptr + row_id * row_bytes + offs, vals, mask=mask)


def main():
    assert torch.cuda.is_available()
    props = torch.cuda.get_device_properties(0)
    results = {
        "device": {
            "name": props.name,
            "sm_count": props.multi_processor_count,
            "compute_capability": f"{props.major}.{props.minor}",
            "total_memory_gb": round(props.total_memory / 1e9, 3),
            "l2_cache_mb": round(props.L2_cache_size / (1024 * 1024), 2),
        }
    }

    # 1. GDDR7 DRAM Bandwidth (2 GB copy, >> 128 MB L2)
    n_bytes = 2 * 1024 * 1024 * 1024  # 2 GiB
    a = torch.empty(n_bytes // 4, dtype=torch.float32, device="cuda")
    b = torch.empty_like(a)
    a.fill_(1.0)
    ms_copy = bench_cuda(lambda: b.copy_(a), warmup=5, iters=30)
    bw_copy_gbs = (2 * n_bytes) / (ms_copy * 1e-3) / 1e9
    # Triad-like: b = a * 2 + 1
    c = torch.empty_like(a)
    c.fill_(2.0)
    ms_add = bench_cuda(lambda: torch.add(a, c, out=b), warmup=5, iters=30)
    bw_triad_gbs = (3 * n_bytes) / (ms_add * 1e-3) / 1e9
    results["dram_bandwidth"] = {
        "copy_2gib_ms": round(ms_copy, 4),
        "copy_bw_gbs": round(bw_copy_gbs, 2),
        "add_2gib_ms": round(ms_add, 4),
        "add_bw_gbs": round(bw_triad_gbs, 2),
    }
    print(f"DRAM Copy BW: {bw_copy_gbs:.1f} GB/s | Add BW: {bw_triad_gbs:.1f} GB/s")
    del a, b, c
    torch.cuda.empty_cache()

    # 2. PCIe H2D / D2H Bandwidth (512 MiB pinned)
    pcie_bytes = 512 * 1024 * 1024
    h_buf = torch.empty(pcie_bytes // 4, dtype=torch.float32, pin_memory=True)
    d_buf = torch.empty(pcie_bytes // 4, dtype=torch.float32, device="cuda")
    ms_h2d = bench_cuda(lambda: d_buf.copy_(h_buf, non_blocking=True), warmup=5, iters=20)
    ms_d2h = bench_cuda(lambda: h_buf.copy_(d_buf, non_blocking=True), warmup=5, iters=20)
    results["pcie_bandwidth"] = {
        "h2d_gbs": round(pcie_bytes / (ms_h2d * 1e-3) / 1e9, 2),
        "d2h_gbs": round(pcie_bytes / (ms_d2h * 1e-3) / 1e9, 2),
    }
    print(f"PCIe H2D: {results['pcie_bandwidth']['h2d_gbs']:.2f} GB/s | D2H: {results['pcie_bandwidth']['d2h_gbs']:.2f} GB/s")
    del h_buf, d_buf
    torch.cuda.empty_cache()

    # 3. Random 128B Gather (simulating 19 GiB PLE FP8 table on GPU vs Pinned Host UVA)
    # Use 8 GiB table (64M rows x 128B) to stay fast on alloc while exceeding L2 & TLB
    num_rows = 64 * 1024 * 1024  # 8 GiB
    row_bytes = 128
    d_table = torch.randint(0, 127, (num_rows, row_bytes), dtype=torch.uint8, device="cuda")
    h_table = torch.empty((num_rows, row_bytes), dtype=torch.uint8, pin_memory=True)
    h_table.zero_()
    # Get CUDA UVA view of pinned host table
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
    uva_table = get_accelerator_view_from_cpu_tensor(h_table)

    ple_gather = {}
    for tokens in [1, 4, 32, 128, 384, 1024]:
        n_lookups = tokens * 16  # 16 ngram heads per token
        ids = torch.randint(0, num_rows, (n_lookups,), dtype=torch.int64, device="cuda")
        out = torch.empty((n_lookups, row_bytes), dtype=torch.uint8, device="cuda")
        ms_gpu = bench_cuda(
            lambda: _gather_128b_kernel[(n_lookups,)](d_table, ids, out, row_bytes, BLOCK_D=128),
            warmup=10,
            iters=100,
        )
        ms_uva = bench_cuda(
            lambda: _gather_128b_kernel[(n_lookups,)](uva_table, ids, out, row_bytes, BLOCK_D=128),
            warmup=10,
            iters=100,
        )
        ple_gather[str(tokens)] = {
            "lookups": n_lookups,
            "gpu_vram_us": round(ms_gpu * 1000, 2),
            "pinned_uva_us": round(ms_uva * 1000, 2),
            "speedup": round(ms_uva / ms_gpu, 2),
        }
        print(f"PLE gather T={tokens:4d} ({n_lookups:5d} rows): GPU={ms_gpu*1000:7.1f} us vs UVA={ms_uva*1000:8.1f} us ({ms_uva/ms_gpu:.1f}x)")
    results["ple_gather_8gib"] = ple_gather
    del d_table, h_table, uva_table
    torch.cuda.empty_cache()

    # 4. Peak GEMM Compute (BF16 & FP8)
    gemm_peak = {}
    M, N, K = 8192, 8192, 8192
    x_bf16 = torch.randn((M, K), dtype=torch.bfloat16, device="cuda")
    w_bf16 = torch.randn((N, K), dtype=torch.bfloat16, device="cuda")
    ms_bf16 = bench_cuda(lambda: torch.nn.functional.linear(x_bf16, w_bf16), warmup=10, iters=40)
    tflops_bf16 = (2 * M * N * K) / (ms_bf16 * 1e-3) / 1e12
    gemm_peak["bf16_8192"] = {"ms": round(ms_bf16, 4), "tflops": round(tflops_bf16, 2)}

    # FP8 scaled_mm (per-tensor scale)
    x_fp8 = x_bf16.to(torch.float8_e4m3fn)
    w_fp8 = w_bf16.to(torch.float8_e4m3fn).t()  # col-major [K, N]
    sa = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    sb = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    ms_fp8 = bench_cuda(
        lambda: torch._scaled_mm(x_fp8, w_fp8, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16),
        warmup=10,
        iters=40,
    )
    tflops_fp8 = (2 * M * N * K) / (ms_fp8 * 1e-3) / 1e12
    gemm_peak["fp8_8192"] = {"ms": round(ms_fp8, 4), "tflops": round(tflops_fp8, 2)}
    print(f"Peak GEMM 8192^3: BF16 = {tflops_bf16:.1f} TFLOPS | FP8 = {tflops_fp8:.1f} TFLOPS")
    results["gemm_peak"] = gemm_peak
    del x_bf16, w_bf16, x_fp8, w_fp8
    torch.cuda.empty_cache()

    # 5. Qwen4-35B-A3B exact BF16 dense shapes BW efficiency (lm_head, gdn_qkvz, gdn_out)
    shapes = [
        ("lm_head", 248320, 2048),
        ("gdn_qkvz", 12288, 2048),
        ("qsa_qkv_idx", 9856, 2048),
        ("attn_out", 2048, 4096),
    ]
    shape_res = {}
    for name, N, K in shapes:
        w = torch.randn((N, K), dtype=torch.bfloat16, device="cuda")
        shape_res[name] = {}
        for m in [1, 4, 32, 128, 384]:
            x = torch.randn((m, K), dtype=torch.bfloat16, device="cuda")
            ms = bench_cuda(lambda: torch.nn.functional.linear(x, w), warmup=10, iters=100)
            w_bytes = N * K * 2 + m * (K + N) * 2
            eff_bw = w_bytes / (ms * 1e-3) / 1e9
            tflops = (2 * m * N * K) / (ms * 1e-3) / 1e12
            shape_res[name][str(m)] = {
                "us": round(ms * 1000, 2),
                "eff_bw_gbs": round(eff_bw, 1),
                "tflops": round(tflops, 2),
            }
        del w
    results["qwen4_bf16_shapes"] = shape_res

    os.makedirs("/content/results", exist_ok=True)
    with open("/content/results/hw_microbench.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved /content/results/hw_microbench.json")


if __name__ == "__main__":
    main()
