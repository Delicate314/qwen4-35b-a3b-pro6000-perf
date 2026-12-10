import os

vllm_dir = os.path.dirname(__import__("vllm").__file__)

def show(relpath, start=1, end=200):
    p = os.path.join(vllm_dir, relpath)
    print(f"\n================ {relpath} (L{start}-L{end}) ================")
    with open(p) as f:
        lines = f.readlines()
    for i, line in enumerate(lines[start-1:end], start):
        print(f"{i:4d}: {line}", end="")

show("models/qwen4_exp/nvidia/low_latency_gemm.py", 181, 420)
show("models/qwen4_exp/common/ngram_embedding.py", 1, 220)
show("models/qwen4_exp/nvidia/model.py", 1, 220)
show("config/vllm.py", 130, 220)
show("config/cache.py", 315, 390)
show("models/qwen4_exp/nvidia/mtp.py", 1, 160)
