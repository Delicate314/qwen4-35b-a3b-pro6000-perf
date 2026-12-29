#!/usr/bin/env python3
"""
Standalone B300 (SM103) kernel tuner & correctness verifier for the two biggest
QSA bottlenecks exposed by live nsys on B300:
  1. Prefill: _sparse_gqa_prefill & _sparse_gqa_chunk_prefill (currently 48.2ms / 25.2% of 14.5K Prefill,
     stuck on L20 fallback BLOCK_N=16, num_warps=1, num_stages=2 -> 4.2% MFU!).
  2. Decode:  _compact_kv (currently 6.54ms / 19.3% of C=128 Decode, only 19.6% of 8 TB/s,
     zero-filling all 2048 cols even when valid_count << 2048!).
Runs isolated on CUDA_VISIBLE_DEVICES=2 with bit-exact / BF16-tolerance verification.
"""
import math
import time
import torch
import triton
import triton.language as tl

from sglang.srt.layers.attention.qsa.sparse_attn import (
    _sparse_gqa_prefill,
    _sparse_gqa_chunk_prefill,
    _compact_kv,
)

device = torch.device("cuda:0")
torch.manual_seed(42)

L2_FLUSH = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.float32, device=device)


def bench(fn, warmup=5, iters=20, flush=True):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        if flush:
            L2_FLUSH.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    mid = ts[len(ts) // 4 : 3 * len(ts) // 4]
    return sum(mid) / len(mid)


# ------------------------------------------------------------------------------
# Part 1: Tune _sparse_gqa_prefill (Q=[8192, 16, 256], K,V=[8192, 2, 256], topk=2048)
# ------------------------------------------------------------------------------
print("=== PART 1: B300 _sparse_gqa_prefill (N=8192, H=16, KVH=2, D=256, topk=2048) ===", flush=True)
N = 8192
H, KVH, D, TOPK = 16, 2, 256, 2048
GROUP = H // KVH
scale = 1.0 / math.sqrt(D)

q = torch.randn((N, H, D), dtype=torch.bfloat16, device=device)
k = torch.randn((N, KVH, D), dtype=torch.bfloat16, device=device)
v = torch.randn((N, KVH, D), dtype=torch.bfloat16, device=device)
cu_seqlens = torch.tensor([0, N], dtype=torch.int32, device=device)

# Realistic QSA block-64 sorted topk indices (causal)
# Each query row selects 32 blocks of 64 consecutive tokens (32*64 = 2048)
indices = torch.full((N, TOPK), -1, dtype=torch.int32, device=device)
for r in range(N):
    vis = min(r + 1, TOPK)
    # Contiguous recent + block-strided older tokens (realistic QSA pattern)
    if r + 1 <= TOPK:
        indices[r, :vis] = torch.arange(vis, dtype=torch.int32, device=device)
    else:
        n_blocks = TOPK // 64
        max_blk = (r + 1) // 64
        # pick 32 distinct blocks deterministically
        step = max(1, max_blk // n_blocks)
        blks = torch.arange(0, n_blocks, device=device, dtype=torch.int32) * step
        blks = torch.clamp(blks, max=max(0, max_blk - 1))
        toks = (blks[:, None] * 64 + torch.arange(64, device=device, dtype=torch.int32)[None, :]).reshape(-1)
        indices[r, :] = toks[:TOPK]


def run_prefill(bn, warps, stages, out):
    _sparse_gqa_prefill[(N, KVH)](
        q, k, v, out, indices, cu_seqlens, scale, TOPK,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        indices.stride(0), 0, indices.stride(1),
        NUM_KV_HEADS=KVH, GROUP_SIZE=GROUP, BLOCK_M=16, BLOCK_N=bn, HEAD_DIM=D,
        num_warps=warps, num_stages=stages,
    )


out_ref = torch.empty_like(q)
t_base = bench(lambda: run_prefill(16, 1, 2, out_ref), warmup=3, iters=10, flush=False)
# Exact FLOPs for N=8192, topk=2048 causal
pairs = TOPK * TOPK / 2 + (N - TOPK) * TOPK
flops_1l = H * 4 * D * pairs
print(f"  [BASELINE L20 cfg] BN= 16 warps=1 stages=2 -> {t_base*1000:7.1f} us/L (10L={t_base*10:5.2f} ms) | {flops_1l/(t_base*1e9):6.1f} TFLOPS (MFU={flops_1l/(t_base*1e9)/2250*100:4.1f}%)", flush=True)

# Sweep Triton configs
best_cfg = (16, 1, 2)
best_t = t_base
for bn in [16, 32, 64, 128]:
    for warps in [1, 2, 4, 8]:
        for stages in [1, 2, 3, 4]:
            if (bn, warps, stages) == (16, 1, 2):
                continue
            out = torch.empty_like(q)
            try:
                t = bench(lambda: run_prefill(bn, warps, stages, out), warmup=3, iters=10, flush=False)
                diff = (out - out_ref).abs().max().item()
                tf = flops_1l / (t * 1e9)
                speedup = t_base / t
                if t < best_t:
                    best_t = t
                    best_cfg = (bn, warps, stages)
                if speedup > 1.35:
                    print(f"  BN={bn:3d} warps={warps} stages={stages} -> {t*1000:7.1f} us/L (10L={t*10:5.2f} ms) | {speedup:4.2f}x | {tf:6.1f} TFLOPS (MFU={tf/2250*100:4.1f}%) maxdiff={diff:.4f}", flush=True)
            except Exception as e:
                pass
print(f"  => BEST Triton _sparse_gqa_prefill: BN={best_cfg[0]} warps={best_cfg[1]} stages={best_cfg[2]} -> {best_t*1000:.1f} us/L ({t_base/best_t:.2f}x speedup!)", flush=True)

# Also test block-contiguous QSA gather kernel! (Since QSA indices come in blocks of 64 contiguous tokens!)
# In block-64 contiguous mode, each block of 64 tokens shares ONE base index `tok0 = indices[row, start]`,
# so loading K[tok0:tok0+64, :] is a 100% CONTIGUOUS 2D block load (TMA / vectorized 128-bit)!
@triton.jit
def _sparse_gqa_prefill_block64(
    q, k, v, out, indices, cu_seqlens, scale, topk,
    sq_m: tl.constexpr, sq_h: tl.constexpr, sq_d: tl.constexpr,
    sk_n: tl.constexpr, sk_h: tl.constexpr, sk_d: tl.constexpr,
    sv_n: tl.constexpr, sv_h: tl.constexpr, sv_d: tl.constexpr,
    so_m: tl.constexpr, so_h: tl.constexpr, so_d: tl.constexpr,
    si_m: tl.constexpr, si_g: tl.constexpr, si_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr, GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    """Optimized sparse GQA prefill exploiting contiguous 64-token QSA blocks when applicable,
    falling back seamlessly per-tile if non-contiguous."""
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    seq_start = tl.load(cu_seqlens + batch).to(tl.int64)
    seq_end = tl.load(cu_seqlens + batch + 1).to(tl.int64)
    query_relative = tl.program_id(0).to(tl.int64)
    query = seq_start + query_relative
    if query >= seq_end:
        return
    row_topk = tl.minimum(topk, query_relative + 1)
    row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    head_start = group * GROUP_SIZE
    q_values = tl.load(
        q + query * sq_m + (head_start + offs_h[:, None]) * sq_h + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None], other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + seq_start * sk_n + group * sk_h
    v_base = v + seq_start * sv_n + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        # Fast contiguous check: if indices[start] >= 0 and indices[start + BLOCK_N - 1] == indices[start] + BLOCK_N - 1
        t0 = tl.load(idx_row + start * si_n)
        t_last = tl.load(idx_row + (start + BLOCK_N - 1) * si_n, mask=(start + BLOCK_N - 1) < topk, other=-1)
        is_contig = (t0 >= 0) & (t_last == t0 + BLOCK_N - 1)
        if is_contig:
            tok_c = t0.to(tl.int64) + offs_n
            keys = tl.load(k_base + tok_c[None, :] * sk_n + offs_d[:, None] * sk_d)
            values = tl.load(v_base + tok_c[:, None] * sv_n + offs_d[None, :] * sv_d)
            scores = tl.dot(q_values, keys)
        else:
            token = tl.load(idx_row + current * si_n, mask=current < topk, other=-1)
            valid = token >= 0
            keys = tl.load(k_base + token[None, :] * sk_n + offs_d[:, None] * sk_d, mask=valid[None, :], other=0.0)
            values = tl.load(v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d, mask=valid[:, None], other=0.0)
            scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.math.exp2(scores - next_max[:, None])
        accumulator = tl.dot(probabilities.to(values.dtype), values, accumulator * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    output = accumulator / normalizer[:, None]
    tl.store(out + query * so_m + (head_start + offs_h[:, None]) * so_h + offs_d[None, :] * so_d, output, mask=(offs_h < GROUP_SIZE)[:, None])

print("\n--- Testing Contiguous-Block Fast-Path _sparse_gqa_prefill_block64 ---", flush=True)
for bn in [32, 64]:
    for warps in [2, 4, 8]:
        for stages in [2, 3, 4]:
            out = torch.empty_like(q)
            try:
                t = bench(lambda: _sparse_gqa_prefill_block64[(N, KVH)](
                    q, k, v, out, indices, cu_seqlens, scale, TOPK,
                    q.stride(0), q.stride(1), q.stride(2),
                    k.stride(0), k.stride(1), k.stride(2),
                    v.stride(0), v.stride(1), v.stride(2),
                    out.stride(0), out.stride(1), out.stride(2),
                    indices.stride(0), 0, indices.stride(1),
                    NUM_KV_HEADS=KVH, GROUP_SIZE=GROUP, BLOCK_M=16, BLOCK_N=bn, HEAD_DIM=D,
                    num_warps=warps, num_stages=stages,
                ), warmup=3, iters=10, flush=False)
                diff = (out - out_ref).abs().max().item()
                tf = flops_1l / (t * 1e9)
                print(f"  BLK64 BN={bn:2d} warps={warps} stages={stages} -> {t*1000:7.1f} us/L (10L={t*10:5.2f} ms) | {t_base/t:4.2f}x | {tf:6.1f} TFLOPS (MFU={tf/2250*100:4.1f}%) maxdiff={diff:.4f}", flush=True)
            except Exception as e:
                pass

# Also test CUDA C++ sparse_gqa_prefill_sm120 on SM103!
print("\n--- Testing SGLang CUDA C++ sparse_gqa_prefill_sm120 on B300 (SM103) ---", flush=True)
try:
    from sglang.kernels.ops.attention.sparse_gqa_prefill_sm120 import sparse_gqa_prefill_sm120
    t_cu = bench(lambda: sparse_gqa_prefill_sm120(q, k, v, N, indices, cu_seqlens, scale), warmup=3, iters=10, flush=False)
    out_cu = sparse_gqa_prefill_sm120(q, k, v, N, indices, cu_seqlens, scale)
    diff_cu = (out_cu - out_ref).abs().max().item()
    tf_cu = flops_1l / (t_cu * 1e9)
    print(f"  CUDA C++ sm120 kernel on B300 -> {t_cu*1000:7.1f} us/L (10L={t_cu*10:5.2f} ms) | {t_base/t_cu:4.2f}x | {tf_cu:6.1f} TFLOPS (MFU={tf_cu/2250*100:4.1f}%) maxdiff={diff_cu:.4f}", flush=True)
except Exception as e:
    print(f"  CUDA C++ sm120 err: {e}", flush=True)

# ------------------------------------------------------------------------------
# Part 2: Tune & Optimize _compact_kv (C=128 Decode, topk=2048, page=64)
# ------------------------------------------------------------------------------
print("\n=== PART 2: B300 _compact_kv (C=128, heads=2, dim=256, topk=2048, page=64) ===", flush=True)
BS = 128
POOL_TOKS = 131072
k_pool = torch.randn((POOL_TOKS, KVH, D), dtype=torch.bfloat16, device=device)
v_pool = torch.randn((POOL_TOKS, KVH, D), dtype=torch.bfloat16, device=device)
req_to_token = torch.arange(BS * 2048, dtype=torch.int32, device=device).reshape(BS, 2048) % POOL_TOKS
req_indices = torch.arange(BS, dtype=torch.int32, device=device)
cu_strided = torch.arange(BS + 1, dtype=torch.int32, device=device) * TOPK
out_k = torch.empty((BS * TOPK, KVH, D), dtype=torch.bfloat16, device=device)
out_v = torch.empty((BS * TOPK, KVH, D), dtype=torch.bfloat16, device=device)

@triton.jit
def _compact_kv_opt(
    k, v, req_to_token, req_indices, indices, seq_lens, valid_counts, cu_k, out_k, out_v,
    topk: tl.constexpr, heads: tl.constexpr, dim: tl.constexpr,
    req_stride: tl.constexpr, idx_stride: tl.constexpr,
    pad_cols: tl.constexpr, page_size: tl.constexpr,
    BLOCK_TOPK: tl.constexpr, BLOCK_D: tl.constexpr,
):
    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    actual_valid = tl.load(valid_counts + batch)
    vis_cols = ((actual_valid + page_size - 1) // page_size) * page_size
    if block * BLOCK_TOPK >= vis_cols:
        return
    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)
    dims = tl.arange(0, BLOCK_D)
    length = tl.load(seq_lens + batch)
    req = tl.load(req_indices + batch)
    pack_start = tl.load(cu_k + batch)
    positions = tl.load(indices + batch * idx_stride + cols, mask=cols < topk, other=-1)
    valid = (cols < actual_valid) & (positions >= 0) & (positions < length)
    slots = tl.load(req_to_token + req * req_stride + tl.where(valid, positions, 0), mask=valid, other=0)
    src = slots.to(tl.int64)[:, None] * heads * dim + head * dim + dims[None, :]
    dst = (pack_start + cols).to(tl.int64)[:, None] * heads * dim + head * dim + dims[None, :]
    load_mask = valid[:, None] & (dims[None, :] < dim)
    store_mask = (cols < vis_cols)[:, None] & (dims[None, :] < dim)
    keys = tl.load(k + src, mask=load_mask, other=0.0)
    values = tl.load(v + src, mask=load_mask, other=0.0)
    tl.store(out_k + dst, keys, mask=store_mask)
    tl.store(out_v + dst, values, mask=store_mask)

for seq_len in [300, 1024, 2048]:
    seq_lens = torch.full((BS,), seq_len, dtype=torch.int32, device=device)
    valid_counts = torch.full((BS,), min(seq_len, TOPK), dtype=torch.int32, device=device)
    idx_c = torch.full((BS, TOPK), -1, dtype=torch.int32, device=device)
    idx_c[:, :min(seq_len, TOPK)] = torch.arange(min(seq_len, TOPK), dtype=torch.int32, device=device)[None, :]

    t_orig = bench(lambda: _compact_kv[(BS, KVH, triton.cdiv(TOPK, 16))](
        k_pool, v_pool, k_pool, v_pool, req_to_token, req_indices, idx_c, seq_lens, cu_strided, out_k, out_v,
        TOPK, KVH, D, req_to_token.stride(0), idx_c.stride(0), TOPK,
        BLOCK_TOPK=16, BLOCK_D=256, ZERO_FILL=True, FP4=False, num_warps=8,
    ), warmup=5, iters=20, flush=True)
    ref_k = out_k.clone()
    ref_v = out_v.clone()
    print(f"  [seq_len={seq_len:4d}] ORIG _compact_kv (BT=16, w=8, full zero-fill) -> {t_orig*1000:6.1f} us/L (10L={t_orig*10:5.2f} ms)", flush=True)

    for bt in [16, 32, 64]:
        for w in [4, 8]:
            out_k.zero_()
            out_v.zero_()
            t_opt = bench(lambda: _compact_kv_opt[(BS, KVH, triton.cdiv(TOPK, bt))](
                k_pool, v_pool, req_to_token, req_indices, idx_c, seq_lens, valid_counts, cu_strided, out_k, out_v,
                TOPK, KVH, D, req_to_token.stride(0), idx_c.stride(0), TOPK, 64,
                BLOCK_TOPK=bt, BLOCK_D=256, num_warps=w,
            ), warmup=5, iters=20, flush=True)
            # Verify visible region [0 : ceil(valid/64)*64] is BIT-EXACT
            vis = ((min(seq_len, TOPK) + 63) // 64) * 64
            ok_k = torch.equal(out_k.view(BS, TOPK, KVH, D)[:, :vis], ref_k.view(BS, TOPK, KVH, D)[:, :vis])
            ok_v = torch.equal(out_v.view(BS, TOPK, KVH, D)[:, :vis], ref_v.view(BS, TOPK, KVH, D)[:, :vis])
            bytes_vis = BS * vis * KVH * D * 2 * 2 * 2  # R+W K+V BF16
            bw = bytes_vis / (t_opt * 1e6)
            print(f"    OPT BT={bt:2d} w={w} -> {t_opt*1000:6.1f} us/L (10L={t_opt*10:5.2f} ms) | {t_orig/t_opt:4.2f}x | vis_BW={bw:5.0f} GB/s ({bw/8000*100:4.1f}%) exact={ok_k and ok_v}", flush=True)
