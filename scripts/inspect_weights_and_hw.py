import os
import json
import subprocess
import glob

def sh(cmd):
    print(f"\n=== {cmd} ===")
    res = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if res.stdout:
        print(res.stdout.rstrip())
    if res.stderr:
        print("[stderr]", res.stderr.rstrip())

sh("cat /content/setup_and_serve.sh")
sh("nvidia-smi -q | grep -E 'Product Name|Architecture|PCIe|Link Gen|Link Width|FB Memory|Total|Used|Free|Clocks|Graphics|SM|Memory|Max Clocks|Power Limit|Default Power|Max Power|Persistence' | head -n 80")

# Exact weight breakdown from model.safetensors.index.json or safetensors headers
model_dir = "/content/models/qwen4-35b-a3b-fp8-abliterated"
from safetensors import safe_open
import collections

by_cat = collections.defaultdict(lambda: [0, 0])  # [params, bytes]
dtype_sizes = {
    "F32": 4, "BF16": 2, "F16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "I32": 4, "I64": 8
}
dtype_counts = collections.Counter()
sample_keys = collections.defaultdict(list)

for sf in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
    with safe_open(sf, framework="pt", device="cpu") as f:
        for k in f.keys():
            sl = f.get_slice(k)
            shape = sl.get_shape()
            dt = str(sl.get_dtype())
            n = 1
            for d in shape:
                n *= d
            b = n * dtype_sizes.get(dt, 2)
            dtype_counts[dt] += n
            if "visual" in k:
                cat = "visual"
            elif "mtp" in k:
                cat = "mtp"
            elif "ple" in k and ("ngram" in k or "embedding" in k):
                cat = f"ple_ngram ({dt})"
            elif "ple" in k:
                cat = f"ple_other ({dt})"
            elif "embed_tokens" in k:
                cat = f"embed_tokens ({dt})"
            elif "lm_head" in k:
                cat = f"lm_head ({dt})"
            elif ".experts." in k:
                cat = f"routed_experts ({dt})"
            elif "shared_expert" in k:
                cat = f"shared_expert ({dt})"
            elif "linear_attn" in k:
                cat = f"linear_attn_gdn ({dt})"
            elif "self_attn.indexer" in k:
                cat = f"qsa_indexer ({dt})"
            elif "self_attn" in k:
                cat = f"qsa_self_attn ({dt})"
            elif "hyper_connection" in k:
                cat = f"hyper_connection ({dt})"
            elif "mlp.gate" in k:
                cat = f"moe_router ({dt})"
            else:
                cat = f"other ({dt})"
            by_cat[cat][0] += n
            by_cat[cat][1] += b
            if len(sample_keys[cat]) < 3:
                sample_keys[cat].append((k, shape, dt))

print("\n=== WEIGHT BREAKDOWN ===")
tot_p, tot_b = 0, 0
for cat, (p, b) in sorted(by_cat.items(), key=lambda x: -x[1][1]):
    tot_p += p
    tot_b += b
    print(f"{cat:35s}: {p/1e9:8.4f} B params | {b/1e9:8.4f} GB ({b/1024**3:7.4f} GiB) | ex: {sample_keys[cat][0]}")
print(f"{'TOTAL':35s}: {tot_p/1e9:8.4f} B params | {tot_b/1e9:8.4f} GB ({tot_b/1024**3:7.4f} GiB)")

# Check GPU device properties via torch (CPU/meta only, no VRAM alloc!)
import torch
props = torch.cuda.get_device_properties(0)
print("\n=== TORCH DEVICE PROPS ===")
print(props)
print("vllm path:", __import__("vllm").__file__)
