#!/usr/bin/env python3
"""
Test ZERO-COPY Blackwell TMA (k.view(KV_LEN, KVH*D)) + warp_specialize=True
for exact Bitmask Block-Sparse FlashAttention on B300 (SM103), measuring FULL
end-to-end latency (bitmask build + tile compact + TMA flash attention) and
verifying exact numerical match against sparse_gqa_fwd_interface_triton.
"""
import math
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_fwd_interface_triton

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


@triton.jit
def _build_mask_and_union_kernel(
    indices_ptr,
    mask32_ptr,
    tile_union_ptr,
    N,
    topk: tl.constexpr,
    si_m: tl.constexpr,
    si_n: tl.constexpr,
    num_words32: tl.constexpr,
    num_k_tiles: tl.constexpr,
    G_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    q_idx = tl.program_id(0)
    if q_idx >= N:
        return
    q_tile = q_idx // G_Q
    offs = tl.arange(0, BLOCK_TOPK)
    for start in range(0, topk, BLOCK_TOPK):
        cols = start + offs
        tok = tl.load(indices_ptr + q_idx.to(tl.int64) * si_m + cols * si_n, mask=cols < topk, other=-1)
        valid = tok >= 0
        word_idx = tl.where(valid, tok >> 5, 0)
        bit = tl.where(valid, (1 << (tok & 31)).to(tl.int32), 0)
        tl.atomic_or(mask32_ptr + q_idx.to(tl.int64) * num_words32 + word_idx, bit, mask=valid)
        k_tile = tl.where(valid, tok // BLOCK_N, 0)
        tl.store(tile_union_ptr + q_tile.to(tl.int64) * num_k_tiles + k_tile, 1, mask=valid)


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
def _sparse_gqa_tma_ws_kernel(
    q_ptr, k_desc, v_desc, out_ptr, mask32_ptr, active_tiles_ptr, active_counts_ptr,
    N, KV_LEN, scale,
    sq_m: tl.constexpr, sq_h: tl.constexpr, sq_d: tl.constexpr,
    so_m: tl.constexpr, so_h: tl.constexpr, so_d: tl.constexpr,
    num_words32: tl.constexpr, num_k_tiles: tl.constexpr,
    GROUP_SIZE: tl.constexpr, G_Q: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    WARP_SPEC: tl.constexpr,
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
    col_off = group * HEAD_DIM

    for i in tl.range(0, cnt, warp_specialize=WARP_SPEC):
        kt = tl.load(tiles_row + i)
        k_start = kt * BLOCK_N
        keys_t = k_desc.load([k_start, col_off])
        values = v_desc.load([k_start, col_off])
        scores = tl.dot(q_vals, tl.trans(keys_t))

        k_valid = (k_start + offs_n) < KV_LEN
        w_lo = tl.load(mask32_ptr + q_idx.to(tl.int64) * num_words32 + (kt * 2), mask=q_valid, other=0)
        w_hi = tl.load(mask32_ptr + q_idx.to(tl.int64) * num_words32 + (kt * 2 + 1), mask=q_valid, other=0)
        w = tl.where((offs_n >= 32)[None, :], w_hi[:, None], w_lo[:, None])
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


def run_e2e_tma(q, k, v, indices, scale, G_Q=16, BN=64, warps=8, stages=3, warp_spec=False):
    N, H, D = q.shape
    KV_LEN, KVH, _ = k.shape
    GROUP = H // KVH
    TOPK = indices.shape[1]
    num_words32 = (KV_LEN + 31) // 32
    num_k_tiles = (KV_LEN + BN - 1) // BN
    num_q_tiles = (N + G_Q - 1) // G_Q
    mask32 = torch.zeros((N, num_words32), dtype=torch.int32, device=q.device)
    tile_union = torch.zeros((num_q_tiles, num_k_tiles), dtype=torch.int8, device=q.device)
    _build_mask_and_union_kernel[(N,)](
        indices, mask32, tile_union, N, TOPK,
        indices.stride(0), indices.stride(1),
        num_words32, num_k_tiles, G_Q, BN, 256,
        num_warps=4,
    )
    active_tiles = torch.empty((num_q_tiles, num_k_tiles), dtype=torch.int32, device=q.device)
    active_counts = torch.empty((num_q_tiles,), dtype=torch.int32, device=q.device)
    _compact_tiles_kernel[(num_q_tiles,)](
        tile_union, active_tiles, active_counts, num_k_tiles, min(1024, triton.next_power_of_2(num_k_tiles))
    )
    k_2d = k.view(KV_LEN, KVH * D)
    v_2d = v.view(KV_LEN, KVH * D)
    k_desc = TensorDescriptor.from_tensor(k_2d, [BN, D])
    v_desc = TensorDescriptor.from_tensor(v_2d, [BN, D])
    out = torch.empty_like(q)
    _sparse_gqa_tma_ws_kernel[(num_q_tiles, KVH)](
        q, k_desc, v_desc, out, mask32, active_tiles, active_counts,
        N, KV_LEN, scale,
        q.stride(0), q.stride(1), q.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        num_words32, num_k_tiles, GROUP, G_Q, G_Q * GROUP, BN, D,
        WARP_SPEC=warp_spec,
        num_warps=warps, num_stages=stages,
    )
    return out, active_counts


def make_clustered_indices(N, TOPK, overlap_mode="realistic"):
    """Vectorized realistic Qwen4 QSA indices (compress_ratio=4, 512 blocks of 4 tokens)."""
    indices = torch.full((N, TOPK), -1, dtype=torch.int32, device=device)
    for r in range(min(N, TOPK)):
        indices[r, : r + 1] = torch.arange(r + 1, dtype=torch.int32, device=device)
    if N <= TOPK:
        return indices
    if overlap_mode == "clustered":
        # Sink (128) + Local (1024) + clustered semantic blocks (32-token spans, realistic attention sinks/paragraphs)
        for q_grp in range(TOPK, N, 64):
            q_end = min(N, q_grp + 64)
            max_span = max(8, (q_grp - 1024) // 32)
            # Pick 28 spans of 32 tokens = 896 tokens (= 224 blocks of 4)
            if max_span > 4:
                spans = (torch.randperm(max_span - 4, device=device)[:28] + 4).sort().values
            else:
                spans = torch.arange(4, 32, device=device)
            span_blks = (spans[:, None] * 8 + torch.arange(8, device=device)[None, :]).reshape(-1)[:224].to(torch.int32)
            sink = torch.arange(0, 32, dtype=torch.int32, device=device)
            for r in range(q_grp, q_end):
                cur_blk = r // 4
                local = torch.arange(max(32, cur_blk - 255), cur_blk + 1, dtype=torch.int32, device=device)
                need = 512 - sink.numel() - local.numel()
                blks = torch.cat([sink, span_blks[:need], local]).sort().values[:512]
                toks = (blks[:, None] * 4 + torch.arange(4, dtype=torch.int32, device=device)[None, :]).reshape(-1)
                toks = torch.where(toks <= r, toks, -1)
                indices[r, : toks.numel()] = toks
    else:
        # Worst-case uniform scatter across entire past
        for r in range(TOPK, N):
            max_blk4 = r // 4
            sel = torch.randperm(max_blk4, device=device)[:511].to(torch.int32)
            blks = torch.cat([sel, torch.tensor([max_blk4], dtype=torch.int32, device=device)]).sort().values[:512]
            toks = (blks[:, None] * 4 + torch.arange(4, dtype=torch.int32, device=device)[None, :]).reshape(-1)
            toks = torch.where(toks <= r, toks, -1)
            indices[r, : toks.numel()] = toks
    return indices


H, KVH, D, TOPK = 16, 2, 256, 2048
scale = 1.0 / math.sqrt(D)

for N in [8192, 14500, 16384]:
    q = torch.randn((N, H, D), dtype=torch.bfloat16, device=device)
    k = torch.randn((N, KVH, D), dtype=torch.bfloat16, device=device)
    v = torch.randn((N, KVH, D), dtype=torch.bfloat16, device=device)
    cu = torch.tensor([0, N], dtype=torch.int32, device=device)
    pairs = TOPK * TOPK / 2 + (N - TOPK) * TOPK
    flops_1l = H * 4 * D * pairs

    for mode in ["clustered", "worst_scatter"]:
        if N == 14500 and mode == "worst_scatter":
            continue
        print(f"\n================ N={N}, mode={mode} ================", flush=True)
        indices = make_clustered_indices(N, TOPK, overlap_mode=mode)
        out_ref = sparse_gqa_fwd_interface_triton(q, k, v, N, indices, cu, scale)
        t_ref = bench(lambda: sparse_gqa_fwd_interface_triton(q, k, v, N, indices, cu, scale))
        tf_ref = flops_1l / (t_ref * 1e9)
        print(f"  [BASE Triton L20]              {t_ref*1000:7.1f} us/L (10L={t_ref*10:5.2f} ms) | {tf_ref:6.1f} TF (MFU={tf_ref/2250*100:4.1f}%)", flush=True)

        for warps, stages, ws in [(8, 2, False), (8, 3, False), (8, 2, True), (8, 3, True), (4, 2, True), (4, 3, True)]:
            try:
                out, ac = run_e2e_tma(q, k, v, indices, scale, G_Q=16, BN=64, warps=warps, stages=stages, warp_spec=ws)
                diff = (out - out_ref).abs().max().item()
                meand = (out - out_ref).abs().mean().item()
                t = bench(lambda: run_e2e_tma(q, k, v, indices, scale, G_Q=16, BN=64, warps=warps, stages=stages, warp_spec=ws))
                tf_eff = flops_1l / (t * 1e9)
                real_pairs = ac.float().sum().item() * 16 * 64
                tf_real = H * 4 * D * real_pairs / (t * 1e9)
                act_pct = ac.float().mean().item() / ((N + 63) // 64) * 2 * 100
                print(
                    f"  [TMA-E2E w={warps} s={stages} ws={str(ws):5s}] {t*1000:7.1f} us/L (10L={t*10:5.2f} ms) | "
                    f"{t_ref/t:5.2f}x | eff={tf_eff:5.1f} TF ({tf_eff/2250*100:4.1f}%) | real={tf_real:6.1f} TF | "
                    f"act={act_pct:4.1f}% | maxd={diff:.4f} meand={meand:.5f}",
                    flush=True,
                )
            except Exception as e:
                print(f"  [TMA-E2E w={warps} s={stages} ws={str(ws):5s}] ERR: {str(e)[:140]}", flush=True)
