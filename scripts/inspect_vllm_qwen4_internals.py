import os
import subprocess

vllm_dir = os.path.dirname(__import__("vllm").__file__)

def sh(cmd):
    print(f"\n=== {cmd} ===")
    res = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if res.stdout:
        print(res.stdout.rstrip())
    if res.stderr:
        print("[stderr]", res.stderr.rstrip())

sh(f"find {vllm_dir}/models/qwen4_exp -type f -name '*.py' | sort")
sh(f"cat {vllm_dir}/config/engram.py")
sh(f"cat {vllm_dir}/config/kernel.py")
sh(f"cat {vllm_dir}/utils/b12x.py")
sh(f"grep -rn 'Qwen4Exp' {vllm_dir}/config/ {vllm_dir}/v1/ {vllm_dir}/model_executor/ 2>/dev/null | head -n 80")
sh(f"grep -rn 'engram_config\|cpu_offload\|use_thp' {vllm_dir}/models/qwen4_exp/ {vllm_dir}/config/ 2>/dev/null | head -n 80")
