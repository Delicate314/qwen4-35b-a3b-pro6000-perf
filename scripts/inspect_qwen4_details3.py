import os
import subprocess

vllm_dir = os.path.dirname(__import__("vllm").__file__)

def show(relpath, start=1, end=200):
    p = os.path.join(vllm_dir, relpath)
    print(f"\n================ {relpath} (L{start}-L{end}) ================")
    with open(p) as f:
        lines = f.readlines()
    for i, line in enumerate(lines[start-1:end], start):
        print(f"{i:4d}: {line}", end="")

show("models/qwen4_exp/nvidia/low_latency_gemm.py", 420, 700)
show("models/qwen4_exp/nvidia/ple_layer.py", 200, 420)
show("models/qwen4_exp/common/ngram_embedding.py", 450, 750)
show("model_executor/layers/fused_moe/experts/triton_or_deep_gemm_moe.py", 1, 140) if os.path.exists(os.path.join(vllm_dir, "model_executor/layers/fused_moe/experts/triton_or_deep_gemm_moe.py")) else None
show("model_executor/layers/quantization/utils/fp8_moe_utils.py", 1, 160) if os.path.exists(os.path.join(vllm_dir, "model_executor/layers/quantization/utils/fp8_moe_utils.py")) else None

res = subprocess.run(f"grep -rn 'TritonOrDeepGemmExperts\\|flashinfer_b12x\\|b12x' {vllm_dir}/model_executor/layers/quantization/fp8.py {vllm_dir}/model_executor/layers/fused_moe/ 2>/dev/null | head -n 60", shell=True, text=True, capture_output=True)
print("\n=== FP8 MoE BACKEND GREP ===")
print(res.stdout)

res2 = subprocess.run(f"grep -rn 'is_flashinfer_qsa_supported\\|primts\\|QWEN4_EXP_QSA' {vllm_dir}/models/qwen4_exp/nvidia/ 2>/dev/null | head -n 50", shell=True, text=True, capture_output=True)
print("\n=== QSA BACKEND GREP ===")
print(res2.stdout)

res3 = subprocess.run(f"grep -rn 'mamba_ssm_cache_dtype\\|mamba_cache_dtype\\|use_replayssm' {vllm_dir}/model_executor/layers/mamba/gdn/ 2>/dev/null | head -n 50", shell=True, text=True, capture_output=True)
print("\n=== GDN MAMBA CACHE GREP ===")
print(res3.stdout)
