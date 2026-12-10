#!/usr/bin/env python3
"""
Analyze Nsight Systems (.nsys-rep) reports for Qwen4-35B-A3B baseline (C=1 and C=64).
Uses `nsys stats` (authoritative CLI reports) + SQLite interval union for exact GPU busy/idle time.
"""
import csv
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
from collections import defaultdict


def run_nsys_stats(rep_path: str, report: str, fmt: str = "csv") -> str:
    cmd = ["nsys", "stats", "--force-export=true", "-r", report, "--format", fmt, rep_path]
    res = subprocess.run(cmd, text=True, capture_output=True)
    if res.returncode != 0:
        print(f"[warn] nsys stats {report} failed: {res.stderr[:300]}", file=sys.stderr)
    return res.stdout


def parse_csv_section(raw: str) -> list[dict]:
    lines = [l for l in raw.splitlines() if l.strip()]
    # Find header line (starts with "Time (%)" or similar CSV header)
    start_idx = 0
    for i, l in enumerate(lines):
        if "," in l and (l.startswith("Time") or l.startswith("API") or l.startswith("Operation") or "Total Time" in l):
            start_idx = i
            break
    reader = csv.DictReader(io.StringIO("\n".join(lines[start_idx:])))
    return list(reader)


def categorize_kernel(name: str) -> str:
    n = name.lower()
    if "ple_embedding" in n or "ple_ngram" in n or "ple_conv" in n or "ple_gate" in n or "_lookup_ple" in n:
        return "PLE_Ngram_and_Conv"
    if "deep_gemm" in n or "fp8_gemm" in n or "sm120" in n and "gemm" in n and "grouped" in n:
        return "MoE_DeepGEMM"
    if "fused_moe" in n or "moe_" in n or "topk" in n and "moe" in n or "per_token_group_quant" in n or "silu_and_mul" in n or "align_block_size" in n or "sort" in n and "expert" in n or "count_expert" in n or "m_indices" in n or "fp8_quant" in n or "triton_poi_fused" in n:
        return "MoE_Routing_Quant_Act"
    if "delta_rule" in n or "gdn" in n or "causal_conv1d" in n or "fused_gdn" in n or "recurrent_gated_delta" in n or "chunk_gated_delta" in n:
        return "GDN_LinearAttn_and_Conv"
    if "qsa" in n or "nvfp4" in n and ("attn" in n or "cache" in n or "qsa" in n) or "indexer" in n or "top_k" in n or "topk" in n and "row" in n or "paged_attn" in n or "flashinfer" in n and "attn" in n:
        return "QSA_SparseAttn_and_Indexer"
    if "hc_" in n or "hyperconnection" in n or "hcupgate" in n or "hcdownsilu" in n or "hc_down" in n or "hc_up" in n:
        return "HyperConnections"
    if "skinny" in n or "gemv" in n:
        return "Dense_SkinnyGEMM_CuTeDSL"
    if "nvjet" in n or "cublas" in n or "cutlass" in n or "gemm" in n or "sgemm" in n or "hgemm" in n:
        return "Dense_cuBLAS_CUTLASS_GEMM"
    if "rms_norm" in n or "rmsnorm" in n or "layernorm" in n or "fused_add_rms" in n or "rotary" in n or "rope" in n:
        return "Norm_and_RoPE"
    if "reject" in n or "sample" in n or "softmax" in n or "argmax" in n or "radix" in n or "draft" in n:
        return "Sampling_and_SpecDecode"
    if "embedding" in n or "gather" in n or "index" in n or "copy" in n or "cat" in n or "elementwise" in n or "vectorized_elementwise" in n or "fill" in n or "reduce" in n:
        return "Elementwise_Copy_Misc"
    return "Other"


def analyze_sqlite_idle(sqlite_path: str) -> dict:
    if not os.path.exists(sqlite_path):
        return {}
    conn = sqlite3.connect(sqlite_path)
    cur = conn.cursor()
    # Get kernel intervals
    cur.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start")
    rows = cur.fetchall()
    if not rows:
        conn.close()
        return {}
    t_min = rows[0][0]
    t_max = max(r[1] for r in rows)
    span_ns = t_max - t_min

    # Union of intervals -> exact GPU active time
    merged = []
    cur_s, cur_e = rows[0]
    for s, e in rows[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))
    busy_ns = sum(e - s for s, e in merged)
    idle_ns = span_ns - busy_ns

    # Analyze gaps > 20 us (host / breakable-graph / sync stalls)
    gaps_us = [(merged[i + 1][0] - merged[i][1]) / 1000.0 for i in range(len(merged) - 1)]
    big_gaps_20 = [g for g in gaps_us if g >= 20.0]
    big_gaps_100 = [g for g in gaps_us if g >= 100.0]

    # Also inspect memcpy + sync APIs
    cur.execute("SELECT COUNT(*), SUM(end - start) FROM CUPTI_ACTIVITY_KIND_MEMCPY")
    mc_cnt, mc_ns = cur.fetchone()
    mc_ns = mc_ns or 0

    conn.close()
    return {
        "capture_span_ms": round(span_ns / 1e6, 2),
        "gpu_busy_ms": round(busy_ns / 1e6, 2),
        "gpu_idle_ms": round(idle_ns / 1e6, 2),
        "gpu_busy_pct": round(100.0 * busy_ns / span_ns, 2) if span_ns > 0 else 0.0,
        "total_kernel_launches": len(rows),
        "gaps_ge_20us_count": len(big_gaps_20),
        "gaps_ge_20us_total_ms": round(sum(big_gaps_20) / 1000.0, 2),
        "gaps_ge_100us_count": len(big_gaps_100),
        "gaps_ge_100us_total_ms": round(sum(big_gaps_100) / 1000.0, 2),
        "max_gap_us": round(max(gaps_us), 1) if gaps_us else 0.0,
        "memcpy_count": mc_cnt,
        "memcpy_total_ms": round(mc_ns / 1e6, 2),
    }


def analyze_report(rep_path: str, label: str) -> dict:
    print(f"\n==================== {label}: {rep_path} ====================")
    kern_csv = run_nsys_stats(rep_path, "cuda_gpu_kern_sum", "csv")
    api_csv = run_nsys_stats(rep_path, "cuda_api_sum", "csv")
    mem_csv = run_nsys_stats(rep_path, "cuda_gpu_mem_time_sum", "csv")

    kerns = parse_csv_section(kern_csv)
    apis = parse_csv_section(api_csv)
    mems = parse_csv_section(mem_csv)

    sqlite_path = rep_path.replace(".nsys-rep", ".sqlite")
    idle_stats = analyze_sqlite_idle(sqlite_path)

    # Category aggregation
    cat_ns = defaultdict(int)
    cat_inst = defaultdict(int)
    cat_top = defaultdict(list)
    total_kern_ns = 0

    top_kernels = []
    for k in kerns:
        name = k.get("Name", "")
        tot_ns = int(k.get("Total Time (ns)", 0) or 0)
        inst = int(k.get("Instances", 0) or 0)
        avg_ns = float(k.get("Avg (ns)", 0) or 0)
        pct_t = float(k.get("Time (%)", 0) or 0)
        total_kern_ns += tot_ns
        cat = categorize_kernel(name)
        cat_ns[cat] += tot_ns
        cat_inst[cat] += inst
        if len(cat_top[cat]) < 3:
            cat_top[cat].append({"name": name[:120], "ms": round(tot_ns / 1e6, 2), "inst": inst, "avg_us": round(avg_ns / 1e3, 2)})
        if len(top_kernels) < 40:
            top_kernels.append({
                "pct": pct_t,
                "total_ms": round(tot_ns / 1e6, 2),
                "instances": inst,
                "avg_us": round(avg_ns / 1e3, 2),
                "category": cat,
                "name": name[:160],
            })

    print("GPU Busy/Idle:", json.dumps(idle_stats, indent=2))
    print("\n--- BY CATEGORY ---")
    cat_summary = []
    for cat, ns in sorted(cat_ns.items(), key=lambda x: -x[1]):
        p = 100.0 * ns / total_kern_ns if total_kern_ns > 0 else 0
        cat_summary.append({
            "category": cat,
            "pct_of_gpu_kern_time": round(p, 2),
            "total_ms": round(ns / 1e6, 2),
            "instances": cat_inst[cat],
            "top_examples": cat_top[cat],
        })
        print(f"  {cat:28s}: {p:6.2f}% | {ns/1e6:7.2f} ms | {cat_inst[cat]:7d} calls")

    print("\n--- TOP 30 KERNELS ---")
    for tk in top_kernels[:30]:
        print(f"  {tk['pct']:5.2f}% | {tk['total_ms']:7.2f} ms | {tk['instances']:6d}x | {tk['avg_us']:7.1f} us | [{tk['category'][:14]:14s}] {tk['name'][:95]}")

    print("\n--- TOP 10 CUDA APIS ---")
    top_apis = []
    for a in apis[:12]:
        nm = a.get("Name", "")
        tot_ns = int(a.get("Total Time (ns)", 0) or 0)
        calls = int(a.get("Num Calls", 0) or 0)
        pct_t = float(a.get("Time (%)", 0) or 0)
        top_apis.append({"pct": pct_t, "total_ms": round(tot_ns / 1e6, 2), "calls": calls, "name": nm})
        print(f"  {pct_t:5.2f}% | {tot_ns/1e6:7.2f} ms | {calls:7d}x | {nm}")

    print("\n--- GPU MEMCPY ---")
    for m in mems[:10]:
        print(" ", dict(m))

    return {
        "label": label,
        "rep_path": rep_path,
        "idle_stats": idle_stats,
        "total_kern_ms": round(total_kern_ns / 1e6, 2),
        "categories": cat_summary,
        "top_kernels": top_kernels,
        "top_apis": top_apis,
        "mem_ops": [dict(m) for m in mems[:10]],
    }


def main():
    out = {}
    for rep, lbl in [
        ("/content/profiles/baseline_nsys.1.nsys-rep", "C1_decode"),
        ("/content/profiles/baseline_nsys.2.nsys-rep", "C64_decode"),
    ]:
        if os.path.exists(rep):
            out[lbl] = analyze_report(rep, lbl)
    os.makedirs("/content/results", exist_ok=True)
    with open("/content/results/nsys_baseline_analysis.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved /content/results/nsys_baseline_analysis.json")


if __name__ == "__main__":
    main()
