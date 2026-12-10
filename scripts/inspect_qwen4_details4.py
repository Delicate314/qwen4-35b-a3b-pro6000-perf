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

show("models/qwen4_exp/nvidia/low_latency_gemm.py", 700, 950)
show("model_executor/layers/fused_moe/oracle/fp8.py", 1, 260)
show("model_executor/layers/fused_moe/experts/triton_or_deep_gemm.py", 1, 140) if os.path.exists(os.path.join(vllm_dir, "model_executor/layers/fused_moe/experts/triton_or_deep_gemm.py")) else None

res = subprocess.run(f"grep -rn 'class TritonOrDeepGemmExperts' {vllm_dir}/model_executor/ 2>/dev/null", shell=True, text=True, capture_output=True)
print("\n=== TritonOrDeepGemmExperts location ===")
print(res.stdout)
for line in res.stdout.strip().splitlines():
    fpath = line.split(":")[0]
    rel = os.path.relpath(fpath, vllm_dir)
    show(rel, 1, 160)

# Check b12x availability
import importlib.util
print("\n=== PACKAGES CHECK ===")
for pkg in ["b12x", "flashinfer", "deep_gemm", "sglang", "triton", "cutlass", "quack"]:
    spec = importlib.util.find_spec(pkg)
    print(f"{pkg:15s}: {spec}")
