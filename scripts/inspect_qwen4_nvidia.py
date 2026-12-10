import os
import subprocess

vllm_dir = os.path.dirname(__import__("vllm").__file__)

def show(relpath, start=1, end=250):
    p = os.path.join(vllm_dir, relpath)
    print(f"\n================ {relpath} (L{start}-L{end}) ================")
    with open(p) as f:
        lines = f.readlines()
    for i, line in enumerate(lines[start-1:end], start):
        print(f"{i:4d}: {line}", end="")

show("models/qwen4_exp/nvidia/ngram_embedding.py", 1, 180)
show("models/qwen4_exp/nvidia/ngram_embedding.py", 415, 560)
show("models/qwen4_exp/nvidia/ple_layer.py", 1, 200)
show("models/qwen4_exp/nvidia/mega_moe.py", 1, 180)
show("models/qwen4_exp/nvidia/low_latency_gemm.py", 1, 180)
show("models/qwen4_exp/nvidia/qsa.py", 1, 160)
