import os
import subprocess
import inspect

vllm_dir = os.path.dirname(__import__("vllm").__file__)
print("vllm_dir:", vllm_dir)

def sh(cmd):
    print(f"\n=== {cmd} ===")
    res = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if res.stdout:
        print(res.stdout.rstrip())
    if res.stderr:
        print("[stderr]", res.stderr.rstrip())

# 1. Find all qwen4 / engram / ple / b12x / mtp / dflash files in vllm
sh(f"find {vllm_dir} -iname '*qwen4*' -o -iname '*engram*' -o -iname '*ple*' -o -iname '*b12x*' -o -iname '*dflash*' | sort")

# 2. Check CLI options for engram, moe-backend, linear-backend, speculative, compilation, kv-cache
sh("vllm serve --help | grep -E 'engram|moe-backend|linear-backend|b12x|cudagraph|compilation|kv-cache-dtype|language-model-only|max-num-batched|max-num-seqs|speculative|async-scheduling|flashinfer|attention-backend|monokernel' -A 2 | head -n 160")
