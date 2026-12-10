#!/usr/bin/env python3


import itertools, json, os, time
import torch
import triton.language as tl
from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe as fm
from sglang.kernels.ops.moe.fused_moe_triton_kernels import invoke_fused_moe_kernel

torch.manual_seed(0)
device = "cuda"
E, N, K, topk = 256, 512, 2048, 8
block_shape = [128, 128]

w1 = torch.randn(E, 2 * N, K, device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
w2 = torch.randn(E, K, N, device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
w1_s = torch.ones(E, (2 * N) // 128, K // 128, device=device, dtype=torch.float32) * 0.01
w2_s = torch.ones(E, K // 128, N // 128, device=device, dtype=torch.float32) * 0.01

def bench_single_gemm(M, w, w_s, cfg, is_down=False):
    N_out, K_in = w.shape[1], w.shape[2]
    rows = M * (topk if is_down else 1)
    xq = torch.randn(rows, K_in, device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    xs = torch.ones((rows, K_in // 128), device=device, dtype=torch.float32) * 0.01
    topk_ids = torch.randint(0, E, (M, topk), device=device, dtype=torch.int32)
    topk_weights = torch.softmax(torch.randn(M, topk, device=device, dtype=torch.float32), dim=-1)
    sorted_token_ids, expert_ids, num_tokens_post_padded = fm.moe_align_block_size(
        topk_ids, cfg["BLOCK_SIZE_M"], E
    )
    out = torch.empty((M, topk, N_out), device=device, dtype=torch.bfloat16)
    def run():
        invoke_fused_moe_kernel(
            xq, w, None, out, xs, w_s, None,
            topk_weights, topk_ids,
            sorted_token_ids, expert_ids, num_tokens_post_padded,
            mul_routed_weight=is_down, top_k=1 if is_down else topk,
            config=cfg, compute_type=tl.bfloat16,
            use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False,
            use_int4_w4a16=False, per_channel_quant=False, block_shape=block_shape,
        )
    run()
    torch.cuda.synchronize()
    iters = 30 if M <= 64 else 10
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    s_ev.record()
    for _ in range(iters):
        run()
    e_ev.record()
    torch.cuda.synchronize()
    return s_ev.elapsed_time(e_ev) * 1000.0 / iters

print("=== SGLang Default Fallback Baseline ===", flush=True)
for M in [1, 8, 16, 32, 64, 128]:
    def_cfg = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 4}
    tu = bench_single_gemm(M, w1, w1_s, def_cfg, is_down=False)
    td = bench_single_gemm(M, w2, w2_s, def_cfg, is_down=True)
    print(f"  DEFAULT M={M:>4}: up={tu:6.1f}us + down={td:6.1f}us = {tu+td:6.1f}us/L ({(tu+td)*40/1000:.2f} ms/40L)", flush=True)

def candidates_for(M):
    bms = [16, 32] if M <= 128 else [16, 32, 64]
    bns = [64, 128] if M <= 128 else [64, 128, 256]
    bks = [128]
    gms = [1, 8, 16, 32]
    warps = [4, 8]
    stages = [2, 3, 4]
    out = []
    for bm, bn, bk, gm, nw, ns in itertools.product(bms, bns, bks, gms, warps, stages):
        if (bm * bk + bn * bk) * ns > 92 * 1024:
            continue
        out.append({"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk, "GROUP_SIZE_M": gm, "num_warps": nw, "num_stages": ns})
    return out

Ms = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096]
best_up, best_down = {}, {}
for M in Ms:
    cands = candidates_for(M)
    bu_t, bu_c = 1e9, None
    bd_t, bd_c = 1e9, None
    for cfg in cands:
        try:
            tu = bench_single_gemm(M, w1, w1_s, cfg, is_down=False)
            if tu < bu_t:
                bu_t, bu_c = tu, cfg
        except Exception:
            pass
        try:
            td = bench_single_gemm(M, w2, w2_s, cfg, is_down=True)
            if td < bd_t:
                bd_t, bd_c = td, cfg
        except Exception:
            pass
    best_up[str(M)] = bu_c
    best_down[str(M)] = bd_c
    print(f"  TUNED   M={M:>4}: up={bu_t:6.1f}us + down={bd_t:6.1f}us = {bu_t+bd_t:6.1f}us/L ({(bu_t+bd_t)*40/1000:.2f} ms/40L) | up={bu_c} | dn={bd_c}", flush=True)

sgl_dir = "/content/sglang_src/python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0"
p_up = os.path.join(sgl_dir, "E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8,block_shape=[128, 128].json")
p_dn = os.path.join(sgl_dir, "E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8,block_shape=[128, 128]_down.json")
with open(p_up, "w") as f:
    json.dump(best_up, f, indent=2)
with open(p_dn, "w") as f:
    json.dump(best_down, f, indent=2)
print("SAVED_OK", p_up, p_dn, flush=True)
