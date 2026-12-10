#!/usr/bin/env python3
"""Summarize all experiment JSONs into a clean Markdown + CSV comparison table."""
import csv
import glob
import json
import os
import sys


def main():
    res_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    files = sorted(f for f in glob.glob(os.path.join(res_dir, "exp*.json")) if not f.endswith("_quality.json"))
    rows = []
    for fp in files:
        with open(fp) as f:
            d = json.load(f)
        tag = d.get("tag", os.path.basename(fp))
        status = d.get("status", "OK")
        runs = d.get("runs", {})
        c1 = runs.get("C1_temp0", {})
        c1_t1 = runs.get("C1_temp1", {})
        pf = runs.get("prefill_sweep", {})
        row = {
            "tag": tag,
            "status": status,
            "C1_avg_tps": c1.get("per_req_decode_tps_avg", ""),
            "C1_peak_tps": c1.get("per_req_decode_tps_max", ""),
            "C1_t1_avg_tps": c1_t1.get("per_req_decode_tps_avg", ""),
            "C1_step_ms": c1.get("avg_step_ms", ""),
            "C1_acc": c1.get("spec_metrics", {}).get("mean_acceptance_length", ""),
            "C1_ttft_ms": c1.get("ttft_ms_avg", ""),
            "PF8k_tps": pf.get("8192", {}).get("prefill_tps", ""),
            "C32_agg": runs.get("C32", {}).get("agg_output_tps", ""),
            "C64_agg": runs.get("C64", {}).get("agg_output_tps", ""),
            "C96_agg": runs.get("C96", {}).get("agg_output_tps", ""),
            "C96_ttft": runs.get("C96", {}).get("ttft_ms_avg", ""),
            "C128_agg": runs.get("C128", {}).get("agg_output_tps", ""),
            "C128_ttft": runs.get("C128", {}).get("ttft_ms_avg", ""),
            "C256_agg": runs.get("C256", {}).get("agg_output_tps", ""),
            "C256_ttft": runs.get("C256", {}).get("ttft_ms_avg", ""),
            "C256_p95": runs.get("C256", {}).get("ttft_ms_p95", ""),
            "C304_agg": runs.get("C304", {}).get("agg_output_tps", ""),
            "C304_ttft": runs.get("C304", {}).get("ttft_ms_avg", ""),
            "C320_agg": runs.get("C320", {}).get("agg_output_tps", ""),
            "C320_ttft": runs.get("C320", {}).get("ttft_ms_avg", ""),
            "C384_agg": runs.get("C384", {}).get("agg_output_tps", ""),
            "C384_ttft": runs.get("C384", {}).get("ttft_ms_avg", ""),
            "C448_agg": runs.get("C448", {}).get("agg_output_tps", ""),
            "C448_ttft": runs.get("C448", {}).get("ttft_ms_avg", ""),
        }
        rows.append(row)

    hdr = [
        "tag", "status", "C1_avg_tps", "C1_peak_tps", "C1_step_ms", "C1_acc", "C1_ttft_ms",
        "PF8k_tps", "C64_agg", "C96_agg", "C128_agg", "C256_agg", "C256_ttft",
        "C304_agg", "C384_agg", "C448_agg"
    ]
    print("| " + " | ".join(hdr) + " |")
    print("| " + " | ".join(["---"] * len(hdr)) + " |")
    for r in rows:
        print("| " + " | ".join(str(r.get(k, "")) for k in hdr) + " |")

    csv_path = os.path.join(res_dir, "summary_experiments.csv")
    if rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved {csv_path}")


if __name__ == "__main__":
    main()
