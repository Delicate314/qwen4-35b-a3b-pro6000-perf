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

sh("nvidia-smi -q -d CLOCK,MEMORY,POWER,TEMPERATURE,PCI | head -n 140")
sh("cat /content/models/qwen4-35b-a3b-fp8-abliterated/config.json")
sh("ls -lh /content/models/qwen4-35b-a3b-fp8-abliterated/")
sh("head -n 250 /content/vllm.log")
sh("echo '--- VLLM LOG TAIL ---'; tail -n 80 /content/vllm.log")
sh("pip list | grep -iE 'vllm|torch|flash|triton|cutlass|deep|gemm|b12|sglang|quack|transformer|xformers|cuda|nv'")
