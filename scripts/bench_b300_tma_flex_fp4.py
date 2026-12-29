#!/usr/bin/env python3
"""
Test 3 high-MFU Blackwell SM103 paths for Qwen4 QSA Prefill (H=16, KVH=2, D=256, topk=2048)
plus _gather_fp4_kv_paged early-exit for FP4 KV Decode (batch=1024 verify rows):
  1. Triton TMA (TensorDescriptor) + compacted active-tile list (no branch in inner loop)
  2. PyTorch 2.16 flex_attention (TRITON & FLASH/CuTe-DSL backends if available) with exact bitmask
  3. _gather_fp4_kv_paged early-exit speedup & bit-exactness verification
"""
import math
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from sglang.srt.layers.attention.qsa.sparse_attn import (
    sparse_gqa_fwd_interface_triton,
    qwen_sparse_fp4_kv_gather_paged_triton,
)

device = torch.device("cuda:0")
torch.manual_seed(42)


def bench(fn, warmup=3, iters=12):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return sum(ts[len(ts) // 4 : 3 * len(ts) // 4]) / max(1, len(ts) // 2)


H, KVH, D, TOPK = 16, 2, 256, 2048
scale = 1.0 / math.sqrt(D)


# ------------------------------------------------------------------------------
# 1. Triton TMA + compacted active-tile list
# ------------------------------------------------------------------------------
@triton.jit
def _compact_tiles_kernel(
    tile_union_ptr, active_tiles_ptr, active_counts_ptr,
    num_k_tiles: tl.constexpr, BLOCK_T: tl.constexpr,
):
    qt = tl.program_id(0)
    row_in = tile_union_ptr + qt.to(tl.int64) * num_k_tiles
    row_out = active_tiles_ptr + qt.to(tl.int64) * num_k_tiles
    cnt = 0
    for start in range(0, num_k_tiles, BLOCK_T):
        offs = start + tl.arange(0, BLOCK_T)
        valid = offs < num_k_tiles
        act = tl.load(row_in + offs, mask=valid, other=0) != 0
        pos = cnt + tl.cumsum(act.to(tl.int32), axis=0) - 1
        tl.store(row_out + pos, offs.to(tl.int32), mask=act)
        cnt += tl.sum(act.to(tl.int32), axis=0)
    tl.store(active_counts_ptr + qt, cnt)


@triton.jit
def _sparse_gqa_tma_bitmask_kernel(
    q_ptr, k_desc, v_desc, out_ptr, mask32_ptr, active_tiles_ptr, active_counts_ptr,
    N, KV_LEN, scale,
    sq_m: tl.constexpr, sq_h: tl.constexpr, sq_d: tl.constexpr,
    so_m: tl.constexpr, so_h: tl.constexpr, so_d: tl.constexpr,
    num_words32: tl.constexpr, num_k_tiles: tl.constexpr,
    GROUP_SIZE: tl.constexpr, G_Q: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    q_tile = tl.program_id(0)
    group = tl.program_id(1)
    q_base = q_tile * G_Q
    offs_m = tl.arange(0, BLOCK_M)
    q_local = offs_m // GROUP_SIZE
    h_local = offs_m % GROUP_SIZE
    q_idx = q_base + q_local
    q_valid = q_idx < N
    offs_d = tl.arange(0, HEAD_DIM)
    head_idx = group * GROUP_SIZE + h_local
    q_vals = tl.load(
        q_ptr + q_idx[:, None].to(tl.int64) * sq_m + head_idx[:, None].to(tl.int64) * sq_h + offs_d[None, :] * sq_d,
        mask=q_valid[:, None], other=0.0,
    )
    q_vals = (q_vals * scale * 1.4426950408).to(q_vals.dtype)

    max_val = tl.full([BLOCK_M], -float("inf"), tl.float32)
    norm = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    cnt = tl.load(active_counts_ptr + q_tile)
    tiles_row = active_tiles_ptr + q_tile.to(tl.int64) * num_k_tiles
    head_row_off = group * KV_LEN

    for i in range(0, cnt):
        kt = tl.load(tiles_row + i)
        k_start = kt * BLOCK_N
        keys_t = k_desc.load([head_row_off + k_start, 0])
        values = v_desc.load([head_row_off + k_start, 0])
        scores = tl.dot(q_vals, tl.trans(keys_t))

        k_valid = (k_start + offs_n) < KV_LEN
        if BLOCK_N == 64:
            w_lo = tl.load(mask32_ptr + q_idx.to(tl.int64) * num_words32 + (kt * 2), mask=q_valid, other=0)
            w_hi = tl.load(mask32_ptr + q_idx.to(tl.int64) * num_words32 + (kt * 2 + 1), mask=q_valid, other=0)
            w = tl.where((offs_n >= 32)[None, :], w_hi[:, None], w_lo[:, None])
            tok_ok = ((w >> (offs_n[None, :] & 31)) & 1) != 0
        else:
            w0 = tl.load(mask32_ptr + q_idx.to(tl.int64) * num_words32 + (kt * 4), mask=q_valid, other=0)
            w1 = tl.load(mask32_ptr + q_idx.to(tl.int64) * num_words32 + (kt * 4 + 1), mask=q_valid, other=0)
            w2 = tl.load(mask32_ptr + q_idx.to(tl.int64) * num_words32 + (kt * 4 + 2), mask=q_valid, other=0)
            w3 = tl.load(mask32_ptr + q_idx.to(tl.int64) * num_words32 + (kt * 4 + 3), mask=q_valid, other=0)
            q_seg = offs_n >> 5
            w = tl.where((q_seg == 0)[None, :], w0[:, None],
                tl.where((q_seg == 1)[None, :], w1[:, None],
                tl.where((q_seg == 2)[None, :], w2[:, None], w3[:, None])))
            tok_ok = ((w >> (offs_n[None, :] & 31)) & 1) != 0

        valid = tok_ok & k_valid[None, :] & q_valid[:, None]
        scores = tl.where(valid, scores, -float("inf"))
        tile_max = tl.max(scores, 1)
        next_max = tl.maximum(max_val, tile_max)
        safe_next_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        alpha = tl.where(max_val == -float("inf"), 0.0, tl.math.exp2(max_val - safe_next_max))
        probs = tl.where(valid, tl.math.exp2(scores - safe_next_max[:, None]), 0.0)
        acc = tl.dot(probs.to(values.dtype), values, acc * alpha[:, None])
        norm = norm * alpha + tl.sum(probs, 1)
        max_val = next_max

    out = tl.where(norm[:, None] > 0.0, acc / norm[:, None], 0.0)
    tl.store(
        out_ptr + q_idx[:, None].to(tl.int64) * so_m + head_idx[:, None].to(tl.int64) * so_h + offs_d[None, :] * so_d,
        out.to(out_ptr.dtype.element_ty), mask=q_valid[:, None],
    )


print("=== 1. TRITON TMA + COMPACTED ACTIVE TILE LIST ===", flush=True)
for N in [8192, 16384]:
    q = torch.randn((N, H, D), dtype=torch.bfloat16, device=device)
    k = torch.randn((N, KVH, D), dtype=torch.bfloat16, device=device)
    v = torch.randn((N, KVH, D), dtype=torch.bfloat16, device=device)
    kh = k.transpose(0, 1).contiguous().view(KVH * N, D)
    vh = v.transpose(0, 1).contiguous().view(KVH * N, D)
    pairs = TOPK * TOPK / 2 + (N - TOPK) * TOPK
    for BN in [64, 128]:
        for G_Q, warps, stages in [(16, 8, 2), (16, 8, 3), (16, 8, 4)]:
            try:
                num_words32 = (N + 31) // 32
                num_k_tiles = (N + BN - 1) // BN
                num_q_tiles = (N + G_Q - 1) // G_Q
                mask32 = torch.full((N, num_words32), -1, dtype=torch.int32, device=device)
                tile_union = torch.zeros((num_q_tiles, num_k_tiles), dtype=torch.int8, device=device)
                for qt in range(num_q_tiles):
                    max_kt = min(((qt * G_Q + G_Q - 1) // BN) + 1, num_k_tiles)
                    keep = min(max_kt, max(2048 // BN, int(max_kt * 0.50)))
                    tile_union[qt, :keep] = 1
                active_tiles = torch.empty((num_q_tiles, num_k_tiles), dtype=torch.int32, device=device)
                active_counts = torch.empty((num_q_tiles,), dtype=torch.int32, device=device)
                _compact_tiles_kernel[(num_q_tiles,)](
                    tile_union, active_tiles, active_counts, num_k_tiles, triton.next_power_of_2(num_k_tiles)
                )
                k_desc = TensorDescriptor.from_tensor(kh, [BN, D])
                v_desc = TensorDescriptor.from_tensor(vh, [BN, D])
                out = torch.empty_like(q)

                def run_tma():
                    _sparse_gqa_tma_bitmask_kernel[(num_q_tiles, KVH)](
                        q, k_desc, v_desc, out, mask32, active_tiles, active_counts,
                        N, N, scale,
                        q.stride(0), q.stride(1), q.stride(2),
                        out.stride(0), out.stride(1), out.stride(2),
                        num_words32, num_k_tiles, H // KVH, G_Q, G_Q * (H // KVH), BN, D,
                        num_warps=warps, num_stages=stages,
                    )

                t = bench(run_tma)
                tf_eff = H * 4 * D * pairs / (t * 1e9)
                real_pairs = active_counts.float().sum().item() * G_Q * BN
                tf_real = H * 4 * D * real_pairs / (t * 1e9)
                print(
                    f"  TMA N={N:5d} GQ={G_Q:2d} BN={BN:3d} w={warps} s={stages}: "
                    f"{t*1000:7.1f} us/L (10L={t*10:5.2f} ms) | eff={tf_eff:5.1f} TF ({tf_eff/2250*100:4.1f}%) | real={tf_real:6.1f} TF",
                    flush=True,
                )
            except Exception as e:
                print(f"  TMA N={N:5d} GQ={G_Q:2d} BN={BN:3d} w={warps} s={stages}: ERR {str(e)[:140]}", flush=True)


# ------------------------------------------------------------------------------
# 2. Check PyTorch 2.16 flex_attention (FLASH / TRITON) with exact bitmask!
# ------------------------------------------------------------------------------
print("\n=== 2. PYTORCH 2.16 FLEX_ATTENTION (FLASH/TRITON) ===", flush=True)
try:
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask

    for N in [8192, 16384]:
        q_fa = torch.randn((1, H, N, D), dtype=torch.bfloat16, device=device)
        k_fa = torch.randn((1, KVH, N, D), dtype=torch.bfloat16, device=device)
        v_fa = torch.randn((1, KVH, N, D), dtype=torch.bfloat16, device=device)
        num_words32 = (N + 31) // 32
        mask32 = torch.full((N, num_words32), -1, dtype=torch.int32, device=device)

        def bitmask_score_mod(score, b, h, q_idx, kv_idx):
            w = mask32[q_idx, kv_idx >> 5]
            ok = ((w >> (kv_idx & 31)) & 1) != 0
            return torch.where(ok & (kv_idx <= q_idx), score, -float("inf"))

        def causal_mask_mod(b, h, q_idx, kv_idx):
            return (kv_idx <= q_idx) & ((kv_idx >= q_idx - 2048) | (kv_idx < 128))

        bm = create_block_mask(causal_mask_mod, B=1, H=1, Q_LEN=N, KV_LEN=N, device=device)
        pairs = TOPK * TOPK / 2 + (N - TOPK) * TOPK
        for backend in ["TRITON", "FLASH"]:
            try:
                fn = torch.compile(
                    lambda: flex_attention(
                        q_fa, k_fa, v_fa,
                        score_mod=bitmask_score_mod,
                        block_mask=bm,
                        enable_gqa=True,
                        kernel_options={"BACKEND": backend} if backend == "FLASH" else {},
                    )
                )
                t = bench(fn, warmup=3, iters=10)
                tf = H * 4 * D * pairs / (t * 1e9)
                print(f"  FlexAttn({backend:6s}) N={N:5d}: {t*1000:7.1f} us/L (10L={t*10:5.2f} ms) | eff={tf:6.1f} TF (MFU={tf/2250*100:4.1f}%)", flush=True)
            except Exception as e:
                print(f"  FlexAttn({backend:6s}) N={N:5d}: ERR {str(e)[:150]}", flush=True)
except Exception as e:
    print(f"  FlexAttn import err: {e}", flush=True)


# ------------------------------------------------------------------------------
# 3. _gather_fp4_kv_paged early-exit (batch=1024 verify rows, topk=2048, page=64)
# ------------------------------------------------------------------------------
print("\n=== 3. B300 _gather_fp4_kv_paged EARLY-EXIT (batch=1024 verify rows, topk=2048, page=64) ===", flush=True)
BS = 1024
POOL = 131072
k_fp4 = torch.randint(0, 255, (POOL, KVH, D // 2), dtype=torch.uint8, device=device)
v_fp4 = torch.randint(0, 255, (POOL, KVH, D // 2), dtype=torch.uint8, device=device)
ks_fp4 = torch.randint(0, 255, (POOL, KVH, D // 16), dtype=torch.uint8, device=device)
vs_fp4 = torch.randint(0, 255, (POOL, KVH, D // 16), dtype=torch.uint8, device=device)
req_to_tok = torch.arange(128 * 2048, dtype=torch.int32, device=device).reshape(128, 2048) % POOL
req_idx = torch.arange(BS, dtype=torch.int32, device=device) // 8
out_k = torch.empty((BS * TOPK, KVH, D // 2), dtype=torch.uint8, device=device)
out_v = torch.empty((BS * TOPK, KVH, D // 2), dtype=torch.uint8, device=device)
out_ks = torch.empty((BS * TOPK, KVH, D // 16), dtype=torch.uint8, device=device)
out_vs = torch.empty((BS * TOPK, KVH, D // 16), dtype=torch.uint8, device=device)
q_in = torch.randn((BS, H, D), dtype=torch.bfloat16, device=device)
out_q = torch.empty((BS, H, D), dtype=torch.float8_e4m3fn, device=device)
counts = torch.empty((BS,), dtype=torch.int32, device=device)


@triton.jit
def _gather_fp4_kv_paged_opt(
    k, v, k_scales, v_scales, req_to_token, req_indices, indices, seq_lens,
    out_k, out_v, out_k_scales, out_v_scales, q, out_q, counts,
    q_stride_b, q_stride_h,
    topk: tl.constexpr, heads: tl.constexpr, dim: tl.constexpr,
    page: tl.constexpr, stride: tl.constexpr, req_stride: tl.constexpr,
    idx_stride: tl.constexpr, group: tl.constexpr,
    BLOCK_TOPK: tl.constexpr, BLOCK_COUNT: tl.constexpr, BLOCK_GROUP: tl.constexpr,
):
    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    length = tl.load(seq_lens + batch)
    if block > 0:
        page_start = ((block * BLOCK_TOPK) // page) * page
        p0 = tl.load(indices + batch * idx_stride + page_start, mask=page_start < topk, other=-1)
        if (p0 < 0) | (p0 >= length):
            return
    if block == 0:
        if head == 0:
            count = 0
            for start in range(0, topk, BLOCK_COUNT):
                count_cols = start + tl.arange(0, BLOCK_COUNT)
                count_positions = tl.load(indices + batch * idx_stride + count_cols, mask=count_cols < topk, other=-1)
                count_valid = (count_positions >= 0) & (count_positions < length)
                count += tl.sum(count_valid.to(tl.int32), axis=0)
            tl.store(counts + batch, count)
        q_heads = head * group + tl.arange(0, BLOCK_GROUP)[:, None]
        q_dims = tl.arange(0, dim)[None, :]
        q_mask = q_heads < (head + 1) * group
        q_values = tl.load(q + batch.to(tl.int64) * q_stride_b + q_heads * q_stride_h + q_dims, mask=q_mask)
        tl.store(
            out_q + (batch.to(tl.int64) * heads * group + q_heads) * dim + q_dims,
            tl.clamp(q_values.to(tl.float32), -448.0, 448.0).to(tl.float8e4nv),
            mask=q_mask,
        )
    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)
    req = tl.load(req_indices + batch)
    positions = tl.load(indices + batch * idx_stride + cols, mask=cols < topk, other=-1)
    valid = (positions >= 0) & (positions < length)
    slots = tl.load(req_to_token + req * req_stride + tl.where(valid, positions, 0), mask=valid, other=0).to(tl.int64)
    src = (slots * heads + head)[:, None]
    rows = batch.to(tl.int64) * stride + cols
    token = rows % page
    dst = (((rows // page) * heads + head) * page + token)[:, None]
    load = valid[:, None]
    store = (cols < stride)[:, None]
    codes = tl.arange(0, dim // 2)[None, :]
    tl.store(out_k + dst * (dim // 2) + codes, tl.load(k + src * (dim // 2) + codes, mask=load, other=0), mask=store)
    tl.store(out_v + dst * (dim // 2) + codes, tl.load(v + src * (dim // 2) + codes, mask=load, other=0), mask=store)
    blocks = tl.arange(0, dim // 16)[None, :]
    tl.store(out_k_scales + dst * (dim // 16) + blocks, tl.load(k_scales + src * (dim // 16) + blocks, mask=load, other=0), mask=store)
    lane = (token % 4)[:, None]
    tl.store(
        out_v_scales + (dst - lane) * (dim // 16) + blocks * 4 + lane,
        tl.load(v_scales + src * (dim // 16) + blocks, mask=load, other=0),
        mask=store,
    )


for sl in [300, 1024, 2048]:
    seq_lens = torch.full((BS,), sl, dtype=torch.int32, device=device)
    idx = torch.full((BS, TOPK), -1, dtype=torch.int32, device=device)
    idx[:, :sl] = torch.arange(sl, dtype=torch.int32, device=device)[None, :]
    t_orig = bench(lambda: qwen_sparse_fp4_kv_gather_paged_triton(
        k_fp4, v_fp4, ks_fp4, vs_fp4, req_to_tok, req_idx, idx, seq_lens,
        out_k, out_v, out_ks, out_vs, q_in, out_q, counts, BS, TOPK, TOPK, 64))
    out_k_ref = out_k.clone()
    out_k.zero_()
    for bt, nw in [(16, 4), (32, 4), (32, 8)]:
        t_opt = bench(lambda: _gather_fp4_kv_paged_opt[(BS, KVH, triton.cdiv(TOPK, bt))](
            k_fp4, v_fp4, ks_fp4, vs_fp4, req_to_tok, req_idx, idx, seq_lens,
            out_k, out_v, out_ks, out_vs, q_in, out_q, counts,
            q_in.stride(0), q_in.stride(1), TOPK, KVH, D, 64, TOPK, req_to_tok.stride(0), idx.stride(0),
            H // KVH, BLOCK_TOPK=bt, BLOCK_COUNT=1024, BLOCK_GROUP=8, num_warps=nw))
        vis_pages = (sl + 63) // 64
        ok_r = out_k_ref.view(BS, TOPK // 64, KVH, 64, D // 2)[:, :vis_pages]
        ok_o = out_k.view(BS, TOPK // 64, KVH, 64, D // 2)[:, :vis_pages]
        exact = torch.equal(ok_r, ok_o)
        print(
            f"  [seq={sl:4d}] ORIG={t_orig*1000:6.1f} us/L (10L={t_orig*10:4.2f}ms) | "
            f"OPT(BT={bt:2d},w={nw})={t_opt*1000:6.1f} us/L (10L={t_opt*10:4.2f}ms) | {t_orig/t_opt:4.2f}x | exact={exact}",
            flush=True,
        )
