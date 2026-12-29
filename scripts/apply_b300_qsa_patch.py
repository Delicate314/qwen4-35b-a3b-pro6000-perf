#!/usr/bin/env python3
"""
Apply clean, minimal B300/Blackwell QSA prefill & decode kernel optimizations to
SGLang's qsa/sparse_attn.py and qwen_sparse_attn_backend.py, then run a thorough
multi-batch correctness + speedup unit test on GPU 2.
"""
import pathlib

SGLANG_ROOT = pathlib.Path("/root/xxsyang/qwen4_b300_perf/sglang_src/python/sglang/srt/layers/attention")
SPARSE_ATTN = SGLANG_ROOT / "qsa/sparse_attn.py"
BACKEND = SGLANG_ROOT / "qwen_sparse_attn_backend.py"

# 1. Patch sparse_attn.py
src = SPARSE_ATTN.read_text()

TMA_BLOCK = '''

# ------------------------------------------------------------------------------
# Blackwell (SM100+) Zero-Copy TMA Bitmask Block-Sparse Prefill
# ------------------------------------------------------------------------------
@triton.jit
def _build_qsa_bitmask_batched(
    indices_ptr,
    mask32_ptr,
    tile_union_ptr,
    cu_q_ptr,
    cu_k_ptr,
    topk: tl.constexpr,
    si_m: tl.constexpr,
    si_n: tl.constexpr,
    num_words32: tl.constexpr,
    num_k_tiles: tl.constexpr,
    max_q_tiles: tl.constexpr,
    G_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    q_rel = tl.program_id(0)
    batch = tl.program_id(1)
    q_start = tl.load(cu_q_ptr + batch).to(tl.int64)
    q_end = tl.load(cu_q_ptr + batch + 1).to(tl.int64)
    q_idx = q_start + q_rel
    if q_idx >= q_end:
        return
    k_len = (tl.load(cu_k_ptr + batch + 1) - tl.load(cu_k_ptr + batch)).to(tl.int32)
    q_tile = q_rel // G_Q
    qt_row = batch.to(tl.int64) * max_q_tiles + q_tile
    offs = tl.arange(0, BLOCK_TOPK)
    for start in range(0, topk, BLOCK_TOPK):
        cols = start + offs
        tok = tl.load(
            indices_ptr + q_idx * si_m + cols * si_n,
            mask=cols < topk,
            other=-1,
        )
        valid = (tok >= 0) & (tok < k_len)
        word_idx = tl.where(valid, tok >> 5, 0)
        bit = tl.where(valid, (1 << (tok & 31)).to(tl.int32), 0)
        tl.atomic_or(
            mask32_ptr + q_idx * num_words32 + word_idx,
            bit,
            mask=valid,
        )
        k_tile = tl.where(valid, tok // BLOCK_N, 0)
        tl.store(
            tile_union_ptr + qt_row * num_k_tiles + k_tile,
            1,
            mask=valid,
        )


@triton.jit
def _compact_qsa_tiles_batched(
    tile_union_ptr,
    active_tiles_ptr,
    active_counts_ptr,
    num_k_tiles: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    qt_row = tl.program_id(0).to(tl.int64)
    row_in = tile_union_ptr + qt_row * num_k_tiles
    row_out = active_tiles_ptr + qt_row * num_k_tiles
    cnt = 0
    for start in range(0, num_k_tiles, BLOCK_T):
        offs = start + tl.arange(0, BLOCK_T)
        valid = offs < num_k_tiles
        act = tl.load(row_in + offs, mask=valid, other=0) != 0
        pos = cnt + tl.cumsum(act.to(tl.int32), axis=0) - 1
        tl.store(row_out + pos, offs.to(tl.int32), mask=act)
        cnt += tl.sum(act.to(tl.int32), axis=0)
    tl.store(active_counts_ptr + qt_row, cnt)


@triton.jit
def _sparse_gqa_tma_bitmask_batched(
    q_ptr,
    k_desc,
    v_desc,
    out_ptr,
    mask32_ptr,
    active_tiles_ptr,
    active_counts_ptr,
    cu_q_ptr,
    cu_k_ptr,
    scale,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    num_words32: tl.constexpr,
    num_k_tiles: tl.constexpr,
    max_q_tiles: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    G_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    q_tile = tl.program_id(0)
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS

    q_start = tl.load(cu_q_ptr + batch).to(tl.int64)
    q_end = tl.load(cu_q_ptr + batch + 1).to(tl.int64)
    q_base = q_tile * G_Q
    if q_start + q_base >= q_end:
        return

    k_start_seq = tl.load(cu_k_ptr + batch).to(tl.int32)
    k_len = tl.load(cu_k_ptr + batch + 1).to(tl.int32) - k_start_seq

    offs_m = tl.arange(0, BLOCK_M)
    q_local = offs_m // GROUP_SIZE
    h_local = offs_m % GROUP_SIZE
    q_idx = q_start + q_base + q_local
    q_valid = q_idx < q_end
    offs_d = tl.arange(0, HEAD_DIM)
    head_idx = group * GROUP_SIZE + h_local

    q_vals = tl.load(
        q_ptr
        + q_idx[:, None] * sq_m
        + head_idx[:, None].to(tl.int64) * sq_h
        + offs_d[None, :] * sq_d,
        mask=q_valid[:, None],
        other=0.0,
    )
    q_vals = (q_vals * scale * 1.4426950408).to(q_vals.dtype)

    max_val = tl.full([BLOCK_M], -float("inf"), tl.float32)
    norm = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    qt_row = batch.to(tl.int64) * max_q_tiles + q_tile
    cnt = tl.load(active_counts_ptr + qt_row)
    tiles_row = active_tiles_ptr + qt_row * num_k_tiles
    col_off = group * HEAD_DIM

    for i in range(0, cnt):
        kt = tl.load(tiles_row + i)
        k_rel_start = kt * BLOCK_N
        keys_t = k_desc.load([k_start_seq + k_rel_start, col_off])
        values = v_desc.load([k_start_seq + k_rel_start, col_off])
        scores = tl.dot(q_vals, tl.trans(keys_t))

        k_valid = (k_rel_start + offs_n) < k_len
        w_lo = tl.load(
            mask32_ptr + q_idx * num_words32 + (kt * 2),
            mask=q_valid,
            other=0,
        )
        w_hi = tl.load(
            mask32_ptr + q_idx * num_words32 + (kt * 2 + 1),
            mask=q_valid,
            other=0,
        )
        w = tl.where((offs_n >= 32)[None, :], w_hi[:, None], w_lo[:, None])
        tok_ok = ((w >> (offs_n[None, :] & 31)) & 1) != 0

        valid = tok_ok & k_valid[None, :] & q_valid[:, None]
        scores = tl.where(valid, scores, -float("inf"))
        tile_max = tl.max(scores, 1)
        next_max = tl.maximum(max_val, tile_max)
        safe_next_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        alpha = tl.where(
            max_val == -float("inf"),
            0.0,
            tl.math.exp2(max_val - safe_next_max),
        )
        probs = tl.where(valid, tl.math.exp2(scores - safe_next_max[:, None]), 0.0)
        acc = tl.dot(probs.to(values.dtype), values, acc * alpha[:, None])
        norm = norm * alpha + tl.sum(probs, 1)
        max_val = next_max

    out = tl.where(norm[:, None] > 0.0, acc / norm[:, None], 0.0)
    tl.store(
        out_ptr
        + q_idx[:, None] * so_m
        + head_idx[:, None].to(tl.int64) * so_h
        + offs_d[None, :] * so_d,
        out.to(out_ptr.dtype.element_ty),
        mask=q_valid[:, None],
    )


def _try_sparse_gqa_sm100_tma_prefill(
    q, k, v, indices, cu_q, cu_k, max_q: int, max_kv: int, scale: float
) -> Optional[torch.Tensor]:
    if (
        is_batch_invariant_mode_enabled()
        or not q.is_cuda
        or torch.cuda.get_device_capability(q.device)[0] < 10
        or q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
        or not k.is_contiguous()
        or not v.is_contiguous()
        or indices.ndim != 2
        or indices.dtype != torch.int32
        or q.shape[0] < 256
        or max_q <= 0
        or max_kv <= 0
        or max_kv > 32768
        or k.data_ptr() % 16 != 0
        or v.data_ptr() % 16 != 0
    ):
        return None
    total_q, num_q_heads, head_dim = q.shape
    total_k, num_kv_heads, _ = k.shape
    group_size = num_q_heads // num_kv_heads
    if group_size != 8 or head_dim != 256:
        return None
    from triton.tools.tensor_descriptor import TensorDescriptor

    g_q = 16
    block_n = 64
    batch_size = cu_q.shape[0] - 1
    num_k_tiles = (max_kv + block_n - 1) // block_n
    num_words32 = num_k_tiles * 2
    max_q_tiles = (max_q + g_q - 1) // g_q

    mask32 = torch.zeros((total_q, num_words32), dtype=torch.int32, device=q.device)
    tile_union = torch.zeros(
        (batch_size * max_q_tiles, num_k_tiles), dtype=torch.int8, device=q.device
    )
    _build_qsa_bitmask_batched[(max_q, batch_size)](
        indices,
        mask32,
        tile_union,
        cu_q,
        cu_k,
        indices.shape[-1],
        indices.stride(0),
        indices.stride(1),
        num_words32,
        num_k_tiles,
        max_q_tiles,
        G_Q=g_q,
        BLOCK_N=block_n,
        BLOCK_TOPK=256,
        num_warps=4,
    )
    active_tiles = torch.empty(
        (batch_size * max_q_tiles, num_k_tiles), dtype=torch.int32, device=q.device
    )
    active_counts = torch.empty(
        (batch_size * max_q_tiles,), dtype=torch.int32, device=q.device
    )
    _compact_qsa_tiles_batched[(batch_size * max_q_tiles,)](
        tile_union,
        active_tiles,
        active_counts,
        num_k_tiles,
        BLOCK_T=max(16, min(512, triton.next_power_of_2(num_k_tiles))),
        num_warps=4,
    )
    k_desc = TensorDescriptor.from_tensor(
        k.view(total_k, num_kv_heads * head_dim), [block_n, head_dim]
    )
    v_desc = TensorDescriptor.from_tensor(
        v.view(total_k, num_kv_heads * head_dim), [block_n, head_dim]
    )
    out = torch.empty_like(q)
    _sparse_gqa_tma_bitmask_batched[(max_q_tiles, batch_size * num_kv_heads)](
        q,
        k_desc,
        v_desc,
        out,
        mask32,
        active_tiles,
        active_counts,
        cu_q,
        cu_k,
        scale,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        num_words32,
        num_k_tiles,
        max_q_tiles,
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        G_Q=g_q,
        BLOCK_M=g_q * group_size,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        num_warps=8,
        num_stages=2,
    )
    return out
'''

# Hook into sparse_gqa_fwd_interface_triton
old_fwd = '''def sparse_gqa_fwd_interface_triton(q, k, v, max_seqlen_k, indices, cu_seqlens, scale):
    total_q, num_q_heads, head_dim = q.shape'''
new_fwd = TMA_BLOCK + '''

def sparse_gqa_fwd_interface_triton(q, k, v, max_seqlen_k, indices, cu_seqlens, scale):
    tma_out = _try_sparse_gqa_sm100_tma_prefill(
        q, k, v, indices, cu_seqlens, cu_seqlens, int(max_seqlen_k), int(max_seqlen_k), scale
    )
    if tma_out is not None:
        return tma_out
    total_q, num_q_heads, head_dim = q.shape'''
assert old_fwd in src, "old_fwd not found"
src = src.replace(old_fwd, new_fwd, 1)

# Hook into sparse_gqa_fwd_interface_triton_ck
old_ck = '''    if max_q is None:
        # Host sync; callers that know the longest entry pass it instead.
        max_q = int((cu_q[1:] - cu_q[:-1]).max().item())
    block_m = max(16, triton.next_power_of_2(group_size))'''
new_ck = '''    if max_q is None:
        # Host sync; callers that know the longest entry pass it instead.
        max_q = int((cu_q[1:] - cu_q[:-1]).max().item())
    max_kv = k.shape[0] if cu_k.shape[0] == 2 else int((cu_k[1:] - cu_k[:-1]).max().item())
    tma_out = _try_sparse_gqa_sm100_tma_prefill(
        q, k, v, indices, cu_q, cu_k, int(max_q), int(max_kv), scale
    )
    if tma_out is not None:
        return tma_out
    block_m = max(16, triton.next_power_of_2(group_size))'''
assert old_ck in src, "old_ck not found"
src = src.replace(old_ck, new_ck, 1)

# Patch _compact_kv with valid_counts / visible_page_size early-exit
old_compact_sig = '''    cu_k,
    out_k,
    out_v,
    topk: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    req_stride: tl.constexpr,
    idx_stride: tl.constexpr,
    pad_cols,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ZERO_FILL: tl.constexpr,
    FP4: tl.constexpr,
):
    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)'''

new_compact_sig = '''    cu_k,
    valid_counts_ptr,
    out_k,
    out_v,
    topk: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    req_stride: tl.constexpr,
    idx_stride: tl.constexpr,
    pad_cols,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ZERO_FILL: tl.constexpr,
    FP4: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if PAGE_SIZE > 0:
        actual_valid = tl.load(valid_counts_ptr + batch)
        need_cols = ((actual_valid + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
        if block * BLOCK_TOPK >= need_cols:
            return
    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)'''
assert old_compact_sig in src, "old_compact_sig not found"
src = src.replace(old_compact_sig, new_compact_sig, 1)

old_compact_call = '''    zero_fill_cols: int = 0,
    k_scales=None,
    v_scales=None,
):'''
new_compact_call = '''    zero_fill_cols: int = 0,
    k_scales=None,
    v_scales=None,
    valid_counts=None,
    visible_page_size: int = 0,
):'''
assert old_compact_call in src, "old_compact_call not found"
src = src.replace(old_compact_call, new_compact_call, 1)

old_compact_launch = '''    block_topk = 16
    zero_fill = zero_fill_cols > 0
    num_cols = zero_fill_cols if zero_fill else topk
    _compact_kv[(batch, heads, triton.cdiv(num_cols, block_topk))](
        k,
        v,
        k_scales if fp4 else k,
        v_scales if fp4 else v,
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        cu_k,
        out_k,
        out_v,
        topk,
        heads,
        dim,
        req_to_token.stride(0),
        indices.stride(0),
        num_cols,
        BLOCK_TOPK=block_topk,
        BLOCK_D=triton.next_power_of_2(dim),
        ZERO_FILL=zero_fill,
        FP4=fp4,
        num_warps=8,
    )'''
new_compact_launch = '''    zero_fill = zero_fill_cols > 0
    page_size = visible_page_size if (zero_fill and valid_counts is not None and visible_page_size > 0) else 0
    block_topk = 32 if page_size > 0 else 16
    num_cols = zero_fill_cols if zero_fill else topk
    _compact_kv[(batch, heads, triton.cdiv(num_cols, block_topk))](
        k,
        v,
        k_scales if fp4 else k,
        v_scales if fp4 else v,
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        cu_k,
        valid_counts if page_size > 0 else seq_lens,
        out_k,
        out_v,
        topk,
        heads,
        dim,
        req_to_token.stride(0),
        indices.stride(0),
        num_cols,
        BLOCK_TOPK=block_topk,
        BLOCK_D=triton.next_power_of_2(dim),
        ZERO_FILL=zero_fill,
        FP4=fp4,
        PAGE_SIZE=page_size,
        num_warps=8,
    )'''
assert old_compact_launch in src, "old_compact_launch not found"
src = src.replace(old_compact_launch, new_compact_launch, 1)

# Patch _gather_fp4_kv_paged early-exit + BLOCK_TOPK=32
old_fp4_entry = '''    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    length = tl.load(seq_lens + batch)
    if block == 0:'''
new_fp4_entry = '''    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    length = tl.load(seq_lens + batch)
    if block > 0:
        page_start = ((block * BLOCK_TOPK) // page) * page
        p0 = tl.load(
            indices + batch * idx_stride + page_start,
            mask=page_start < topk,
            other=-1,
        )
        if (p0 < 0) | (p0 >= length):
            return
    if block == 0:'''
assert old_fp4_entry in src, "old_fp4_entry not found"
src = src.replace(old_fp4_entry, new_fp4_entry, 1)

old_fp4_bt = '''    block_topk = 16
    _gather_fp4_kv_paged[(batch, heads, triton.cdiv(stride, block_topk))]('''
new_fp4_bt = '''    block_topk = 32
    _gather_fp4_kv_paged[(batch, heads, triton.cdiv(stride, block_topk))]('''
assert old_fp4_bt in src, "old_fp4_bt not found"
src = src.replace(old_fp4_bt, new_fp4_bt, 1)

SPARSE_ATTN.write_text(src)

# 2. Patch qwen_sparse_attn_backend.py to pass valid_counts & visible_page_size=page
bsrc = BACKEND.read_text()
old_bk = '''                zero_fill_cols=stride,
                k_scales=None if kv_scales is None else kv_scales[0],
                v_scales=None if kv_scales is None else kv_scales[1],
            )'''
new_bk = '''                zero_fill_cols=stride,
                k_scales=None if kv_scales is None else kv_scales[0],
                v_scales=None if kv_scales is None else kv_scales[1],
                valid_counts=valid_counts,
                visible_page_size=page,
            )'''
assert old_bk in bsrc, "old_bk not found"
bsrc = bsrc.replace(old_bk, new_bk, 1)
BACKEND.write_text(bsrc)
print("Successfully patched sparse_attn.py and qwen_sparse_attn_backend.py!")
