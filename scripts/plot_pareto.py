#!/usr/bin/env python3
"""
Generate DeepInfer-style Prefill & Decode Throughput-Latency Pareto Curves for Qwen4-35B-A3B
on NVIDIA B300 (SM103) and NVIDIA RTX PRO 6000 Blackwell (SM120).

Design & visual language aligned directly with deepseek-ai/DeepInfer/examples/sweep/plot_pareto.py:
  - Prefill: Non-cached Input Throughput (tokens/s/GPU) vs. Latency (ms / prefill step)
  - Decode:  Output Throughput (tokens/s/GPU) vs. Per-User Speed (tokens/s/user)
  - Explicit subtitle declaring topology, expert count, precision, context, and spec decoding mode.

Usage:
    uv run --with matplotlib python scripts/plot_pareto.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "images"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PRIMARY_BLUE = "#2a6fd6"
LIGHT_BLUE = "#5b9be8"
TEAL = "#159a74"
ORANGE = "#e07b24"
GRAY = "#7b8794"
PURPLE = "#8864b8"
RED = "#d64545"
SUBTITLE_COLOR = "#555555"


def style_axes(ax, fig, title: str, subtitle: str, xlabel: str, ylabel: str, model_note: str, label_note: str):
    ax.set_xlabel(xlabel, fontsize=12, labelpad=6)
    ax.set_ylabel(ylabel, fontsize=12, labelpad=6)
    ax.set_title(subtitle, fontsize=10.5, color=SUBTITLE_COLOR, loc="left", pad=12)
    fig.suptitle(title, fontsize=14.5, fontweight="bold", x=0.055, y=0.965, ha="left")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(alpha=0.25, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.text(0.5, 0.042, model_note, ha="center", fontsize=10.5, color=SUBTITLE_COLOR)
    fig.text(0.5, 0.012, label_note, ha="center", fontsize=9.5, color=SUBTITLE_COLOR)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def plot_prefill_b300():
    o8b = load_jsonl(ROOT / "results/b300/deepinfer_prefill_O8b_champion.jsonl")
    a9c = load_jsonl(ROOT / "results/b300/deepinfer_prefill_A9_baseline.jsonl")

    fig, ax = plt.subplots(figsize=(9.2, 6.2))

    # O8b Champion (pipelined steady-state non-cached)
    xs_o8 = [r["pipelined_step_latency_ms"] for r in o8b]
    ys_o8 = [r["prefill_tokens_per_s_per_gpu"] for r in o8b]
    lbs_o8 = [f"{r['prefill_batch_size']:,}" for r in o8b]
    ax.plot(
        xs_o8, ys_o8, marker="o", markersize=7.5, linewidth=2.4, color=PRIMARY_BLUE,
        label="O8b Champion (Hybrid Fused MoE MIN=4096 + QSA TMA + chunk=16K)", zorder=4,
    )
    offsets_o8 = {
        "2,048": (12, -15),
        "4,096": (0, 11),
        "8,192": (4, 11),
        "16,384": (0, 11),
        "32,768": (-6, 11),
    }
    for x, y, lb in zip(xs_o8, ys_o8, lbs_o8):
        ox, oy = offsets_o8.get(lb, (0, 10))
        ax.annotate(lb, (x, y), textcoords="offset points", xytext=(ox, oy),
                    ha="center", fontsize=9.5, fontweight="bold", color=PRIMARY_BLUE)

    # A9 config + QSA TMA (chunk=8K, swap_ab)
    xs_a9 = [r["pipelined_step_latency_ms"] for r in a9c]
    ys_a9 = [r["prefill_tokens_per_s_per_gpu"] for r in a9c]
    ax.plot(
        xs_a9, ys_a9, marker="s", markersize=6, linewidth=1.8, linestyle="--", color=GRAY,
        label="A9 Config + QSA TMA (chunk=8K, swap_ab MoE)", zorder=3,
    )
    for x, y, r in zip(xs_a9, ys_a9, a9c):
        if r["prefill_batch_size"] == 8192:
            ax.annotate("8,192", (x, y), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.5, color=GRAY)
        elif r["prefill_batch_size"] == 16384:
            ax.annotate("16,384", (x, y), textcoords="offset points", xytext=(20, 7), ha="left", fontsize=8.5, color=GRAY)
        elif r["prefill_batch_size"] == 32768:
            ax.annotate("32,768", (x, y), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.5, color=GRAY)

    # Unpatched A9 Original Baseline (from live nsys 14.5K pure GPU busy: 174.3ms, 83,207 tok/s)
    ax.scatter([174.3], [83207], marker="*", s=180, color=RED, zorder=5,
               label="A9 Original Unpatched Baseline (nsys 14.5K: 174.3 ms, 83.2K tok/s)")
    ax.annotate("A9 Unpatched\n14.5K (83.2K)", (174.3, 83207), textcoords="offset points",
                xytext=(-12, -32), ha="center", fontsize=8.8, color=RED)

    ax.set_xlim(left=0, right=max(xs_a9) * 1.12)
    ax.set_ylim(bottom=0, top=max(ys_o8) * 1.18)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=9.0)

    style_axes(
        ax, fig,
        title="Prefill: Non-cached Input Throughput vs. Latency (1× B300 SM103)",
        subtitle="TP1 EP1 | 256 experts (NVFP4) | Strict BF16 KV | native /generate (cached=0, zero HTTP tokenizer tax)",
        xlabel="Latency (ms / prefill step)",
        ylabel="Non-cached Input Throughput (tokens/s/GPU)",
        model_note="Qwen4-35B-A3B NVFP4 + DFlash2 (NVIDIA B300 SXM6 AC, 275 GB HBM3e)",
        label_note="Point labels: prefill_batch_size (non-cached tokens per step)",
    )
    out = OUT_DIR / "prefill_pareto_b300.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote {out}")


def plot_decode_b300():
    def load_sweep(name: str):
        d = json.loads((ROOT / "results/b300" / name).read_text())
        return d["concurrency_sweep"], d.get("server_meta", {})

    o8b_sw, _ = load_sweep("O8b_hybrid_fused_moe_mr256_mem68.json")
    o8_sw, _ = load_sweep("O8_hybrid_fused_moe_mr256.json")
    o7_sw, _ = load_sweep("O7_flashinfer_megamoe_bf16kv.json")
    a9_sw, _ = load_sweep("A9_nvfp4_b300_cutedsl_mr128.json")
    b5_sw, _ = load_sweep("B5_fp8_b300_gpuple_figdn_auto.json")

    # Steady-state server peak frontier extracted directly from O8b srv_O8b_hybrid_fused_moe_mr256_mem68.log
    # (exact Decode batch steady-state gen throughput / running-req, decoupled from prefill & finish tail)
    o8b_steady = [
        (1, 746.8, 746.8),
        (8, 565.1, 3390.6),
        (16, 424.5, 5094.1),
        (32, 249.3, 7977.2),
        (64, 284.7, 14802.3),
        (96, 229.3, 16967.1),
        (128, 185.0, 18126.6),
        (192, 144.5, 21390.6),
        (256, 116.6, 23445.0),
    ]
    # Keep strictly monotone Pareto frontier points for clean curve
    o8b_steady_pareto = [
        (1, 746.8, 746.8),
        (8, 565.1, 3390.6),
        (16, 424.5, 5094.1),
        (64, 284.7, 14802.3),
        (96, 229.3, 16967.1),
        (128, 185.0, 18126.6),
        (192, 144.5, 21390.6),
        (256, 116.6, 23445.0),
    ]

    fig, ax = plt.subplots(figsize=(9.2, 6.2))

    # 1. O8b Steady-State Server Peak Frontier (DeepInfer primary blue)
    xs_st = [p[1] for p in o8b_steady_pareto]
    ys_st = [p[2] for p in o8b_steady_pareto]
    ax.plot(
        xs_st, ys_st, marker="o", markersize=7.5, linewidth=2.5, color=PRIMARY_BLUE,
        label="O8b Champion — Steady-State Server Peak (up to 23,445 tok/s/GPU)", zorder=5,
    )
    st_offsets = {
        1: (0, 11),
        8: (6, 10),
        16: (8, 10),
        64: (8, 10),
        96: (4, 11),
        128: (2, 11),
        192: (2, 11),
        256: (-2, 11),
    }
    for c, x, y in o8b_steady_pareto:
        ox, oy = st_offsets[c]
        ax.annotate(f"{c}", (x, y), textcoords="offset points", xytext=(ox, oy),
                    ha="center", fontsize=9.2, fontweight="bold", color=PRIMARY_BLUE)

    # 2. O8b Champion End-to-End Client Wall-Time (apples-to-apples with A9/O7/B5)
    # Use O8 at C=32 (7147.5) or pure O8b series — keep pure O8b_hybrid_fused_moe_mr256_mem68.json!
    xs_o8b = [r["per_req_decode_tps"] for r in o8b_sw]
    ys_o8b = [r["sys_tps"] for r in o8b_sw]
    ax.plot(
        xs_o8b, ys_o8b, marker="o", markersize=6.0, linewidth=2.0, color=TEAL,
        label="O8b Champion — E2E Wall-Time (C=1..256, 16,456 tok/s @ C=256)", zorder=4,
    )
    for r in o8b_sw:
        if r["concurrency"] in (32, 64, 128, 256):
            dy = -15 if r["concurrency"] in (32, 64) else 10
            dx = -14 if r["concurrency"] == 256 else 0
            ax.annotate(f"{r['concurrency']}", (r["per_req_decode_tps"], r["sys_tps"]),
                        textcoords="offset points", xytext=(dx, dy),
                        ha="center", fontsize=8.5, color=TEAL)

    # 3. O7 Native FlashInfer MegaMoE (world_size=1)
    ax.plot(
        [r["per_req_decode_tps"] for r in o7_sw],
        [r["sys_tps"] for r in o7_sw],
        marker="^", markersize=5.8, linewidth=1.7, linestyle=":", color=ORANGE,
        label="O7 Native FlashInfer MegaMoE (world_size=1, C=1..128)", zorder=3,
    )

    # 4. A9 Baseline (Before Opt, MR=128)
    ax.plot(
        [r["per_req_decode_tps"] for r in a9_sw],
        [r["sys_tps"] for r in a9_sw],
        marker="s", markersize=5.5, linewidth=1.7, linestyle="--", color=GRAY,
        label="A9 Baseline — Before Opt (MR=128, FI-GDN 9×, C=1..128)", zorder=3,
    )

    # 5. B5 Lossless FP8 Reference
    ax.plot(
        [r["per_req_decode_tps"] for r in b5_sw],
        [r["sys_tps"] for r in b5_sw],
        marker="D", markersize=5.0, linewidth=1.4, linestyle="-.", color=PURPLE,
        label="B5 Strict Lossless FP8 (MR=128, C=1..128)", zorder=2,
    )

    ax.set_xlim(left=0, right=820)
    ax.set_ylim(bottom=0, top=26800)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.6)

    style_axes(
        ax, fig,
        title="Decode: Output Throughput vs. Interactivity (1× B300 SM103)",
        subtitle="TP1 EP1 | 256 experts (NVFP4 / FP8) | DFlash2 block-8 | Strict BF16 KV | real measured τ ≈ 3.6–4.7",
        xlabel="Per-User Speed (tokens/s/user)",
        ylabel="Output Throughput (tokens/s/GPU)",
        model_note="Qwen4-35B-A3B NVFP4 & FP8 (NVIDIA B300 SXM6 AC, 275 GB HBM3e)",
        label_note="Point labels: concurrent requests per GPU (C=1..256)",
    )
    out = OUT_DIR / "decode_pareto_b300.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote {out}")


def plot_prefill_pro6000():
    exp08a = json.loads((ROOT / "results/exp08a_lossless_triton_k3.json").read_text())["runs"]["prefill_sweep"]
    exp00 = json.loads((ROOT / "results/exp00_baseline.json").read_text())["runs"]["prefill_sweep"]
    exp10d = json.loads((ROOT / "results/exp10d_humming_fp16ssm_k1_langonly.json").read_text())["runs"]["prefill_sweep"]

    fig, ax = plt.subplots(figsize=(9.2, 6.2))

    # vLLM FP8 Optimized (exp08a)
    pts_08a = [exp08a[k] for k in ("128", "2048", "8192")]
    xs_08 = [p["ttft_ms"] for p in pts_08a]
    ys_08 = [p["prefill_tps"] for p in pts_08a]
    ax.plot(
        xs_08, ys_08, marker="o", markersize=7.5, linewidth=2.3, color=PRIMARY_BLUE,
        label="vLLM FP8 Optimized (exp08a Triton SM120, 200 → 7.5K tok)", zorder=4,
    )
    for p in pts_08a:
        ax.annotate(f"{p['actual_prompt_tokens']:,}", (p["ttft_ms"], p["prefill_tps"]),
                    textcoords="offset points", xytext=(0, 11), ha="center",
                    fontsize=9.2, fontweight="bold", color=PRIMARY_BLUE)

    # vLLM FP8 Baseline (exp00)
    pts_00 = [exp00[k] for k in ("128", "2048", "8192")]
    ax.plot(
        [p["ttft_ms"] for p in pts_00], [p["prefill_tps"] for p in pts_00],
        marker="s", markersize=6.0, linewidth=1.7, linestyle="--", color=GRAY,
        label="vLLM FP8 Baseline (exp00 DeepGEMM, 200 → 7.8K tok)", zorder=3,
    )

    # SGLang NVFP4 Exp2A 15.3K Cold E2E (900ms, 16,956 tok/s)
    ax.scatter([900.0], [16956.0], marker="D", s=95, color=TEAL, zorder=5,
               label="SGLang NVFP4 Exp2A (15,260 tok Cold E2E: 900 ms, 17.0K tok/s)")
    ax.annotate("15,260 tok\n(900 ms, 17.0K)", (900.0, 16956.0), textcoords="offset points",
                xytext=(-12, 14), ha="center", fontsize=9.0, fontweight="bold", color=TEAL)

    # SGLang FP8 Lossless 91K note (outside 1s linear axis; show cleanly in lower right away from 15.3K point)
    ax.text(
        0.97, 0.16,
        "Ultra-Long Context (SGLang FP8 Lossless sgl12):\n"
        "• 91,058 tok Cold E2E: 11.50 s (7,918 tok/s/GPU)\n"
        "• 91,113 tok Radix Prefix Hit: 399 ms TTFT (359 tok/s decode)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f7f9fc", edgecolor="#cfd8e3"),
        color="#334155",
    )

    ax.set_xlim(left=0, right=1020)
    ax.set_ylim(bottom=0, top=36500)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.8)

    style_axes(
        ax, fig,
        title="Prefill: Non-cached Input Throughput vs. Latency (1× PRO 6000 SM120)",
        subtitle="TP1 | 256 experts (FP8 / NVFP4 Marlin W4A16) | E2E Cold TTFT (includes HTTP & tokenizer)",
        xlabel="Latency — Cold E2E TTFT (ms)",
        ylabel="Non-cached Input Throughput (tokens/s/GPU)",
        model_note="Qwen4-35B-A3B FP8 & NVFP4 (NVIDIA RTX PRO 6000 Blackwell, 96 GB GDDR7)",
        label_note="Point labels: actual non-cached prompt tokens",
    )
    out = OUT_DIR / "prefill_pareto_pro6000.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote {out}")


def plot_decode_pro6000():
    nv = json.loads((ROOT / "results/nvfp4_concurrency_sweep_c1_c96.json").read_text())["sweep"]
    # Keep CUDA-graphed Pareto portion C=1..32 cleanly, plus note C=64/96
    nv_cg = [r for r in nv if r["concurrency"] <= 32]

    def load_vllm(fn: str, keys: list[str]):
        runs = json.loads((ROOT / "results" / fn).read_text())["runs"]
        out = []
        for k in keys:
            r = runs[k]
            out.append((r["concurrency"], r["per_req_decode_tps_avg"], r["agg_output_tps"]))
        return out

    v00 = load_vllm("exp00_baseline.json", ["C1_temp0", "C8", "C32", "C64", "C96", "C128", "C256"])
    v10b = load_vllm("exp10b_humming_fp16ssm_k2_mm.json", ["C1_temp0", "C8", "C32", "C64", "C96", "C128", "C256", "C304"])
    v10d = load_vllm("exp10d_humming_fp16ssm_k1_langonly.json", ["C1_temp0", "C64", "C128", "C256", "C384", "C448"])

    fig, ax = plt.subplots(figsize=(9.2, 6.2))

    # 1. SGLang NVFP4 + DFlash2 (Interactivity Champion!)
    xs_nv = [r["per_req_decode_tps"] for r in nv_cg]
    ys_nv = [r["sys_tps"] for r in nv_cg]
    ax.plot(
        xs_nv, ys_nv, marker="o", markersize=7.5, linewidth=2.4, color=PRIMARY_BLUE,
        label="SGLang NVFP4 + DFlash2 (Exp2A, C=1..32 CG: 600.5 tok/s/u @ C=1)", zorder=5,
    )
    for r in nv_cg:
        ox, oy = (0, 11) if r["concurrency"] > 1 else (-6, 11)
        ax.annotate(f"{r['concurrency']}", (r["per_req_decode_tps"], r["sys_tps"]),
                    textcoords="offset points", xytext=(ox, oy),
                    ha="center", fontsize=9.2, fontweight="bold", color=PRIMARY_BLUE)

    # 2. vLLM FP8 Balanced (exp10b, k=2, C=1..304)
    ax.plot(
        [p[1] for p in v10b], [p[2] for p in v10b],
        marker="o", markersize=6.0, linewidth=2.1, color=TEAL,
        label="vLLM FP8 Optimized (exp10b FP16-SSM MTP k=2, C=1..304: 8,196 tok/s)", zorder=4,
    )
    for c, x, y in v10b:
        if c in (1, 32, 96):
            ax.annotate(f"{c}", (x, y), textcoords="offset points", xytext=(0, 10),
                        ha="center", fontsize=8.5, color=TEAL)
        elif c == 304:
            ax.annotate("304", (x, y), textcoords="offset points", xytext=(16, 2),
                        ha="left", fontsize=8.8, fontweight="bold", color=TEAL)

    # 3. vLLM FP8 Pure-Text Max (exp10d, k=1, C=64..448) + steady-state peak star
    ax.plot(
        [p[1] for p in v10d], [p[2] for p in v10d],
        marker="D", markersize=5.8, linewidth=1.9, linestyle="-.", color=ORANGE,
        label="vLLM FP8 Pure-Text Max (exp10d MTP k=1, C=1..448: 9,251 wall)", zorder=4,
    )
    ax.annotate("448", (v10d[-1][1], v10d[-1][2]), textcoords="offset points", xytext=(14, 4),
                ha="left", fontsize=9.0, fontweight="bold", color=ORANGE)
    ax.scatter([24.1], [10813.0], marker="*", s=170, color=RED, zorder=6,
               label="vLLM exp10d Steady-State Peak (C=448: 10,813 tok/s/GPU)")
    ax.annotate("10,813 steady\n(C=448)", (24.1, 10813.0), textcoords="offset points",
                xytext=(14, -4), ha="left", fontsize=8.8, fontweight="bold", color=RED)

    # 4. vLLM FP8 Baseline (exp00)
    ax.plot(
        [p[1] for p in v00], [p[2] for p in v00],
        marker="s", markersize=5.5, linewidth=1.7, linestyle="--", color=GRAY,
        label="vLLM FP8 Baseline (exp00 DeepGEMM + FP32-SSM, C=1..256)", zorder=3,
    )

    ax.set_xlim(left=0, right=660)
    ax.set_ylim(bottom=0, top=11900)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.5)

    style_axes(
        ax, fig,
        title="Decode: Output Throughput vs. Interactivity (1× PRO 6000 SM120)",
        subtitle="TP1 | 256 experts | SGLang NVFP4 DFlash2 (interactivity) vs. vLLM FP8 MTP (high-batch throughput)",
        xlabel="Per-User Speed (tokens/s/user)",
        ylabel="Output Throughput (tokens/s/GPU)",
        model_note="Qwen4-35B-A3B FP8 & NVFP4 (NVIDIA RTX PRO 6000 Blackwell, 96 GB GDDR7)",
        label_note="Point labels: concurrent requests per GPU (C=1..448)",
    )
    out = OUT_DIR / "decode_pareto_pro6000.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    plot_prefill_b300()
    plot_decode_b300()
    plot_prefill_pro6000()
    plot_decode_pro6000()
