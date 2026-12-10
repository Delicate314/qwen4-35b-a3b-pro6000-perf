import os
import subprocess
import json

def sh(cmd):
    print(f"\n=== {cmd} ===")
    res = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if res.stdout:
        print(res.stdout.rstrip())
    if res.stderr:
        print("[stderr]", res.stderr.rstrip())

sh("nvidia-smi")
sh("nvidia-smi -q -d CLOCK,MEMORY,POWER,TEMPERATURE,PCI,COMPUTE | head -n 120")
sh("cat /content/start_vllm.sh")
sh("ls -la /content")
sh("df -h / /content /dev/shm")
sh("free -h")
sh("lscpu | head -n 35")
sh("numactl --hardware 2>&1 || true")
sh("cat /sys/kernel/mm/transparent_hugepage/enabled; cat /sys/kernel/mm/transparent_hugepage/defrag; cat /proc/meminfo | grep -i huge")
sh("ps aux | grep -E 'vllm|python' | grep -v grep | head -n 30")
sh("which nsys ncu nvcc cuobjdump vllm python3; nsys --version 2>&1 || true; ncu --version 2>&1 || true; nvcc --version 2>&1 || true")
sh("curl -s http://127.0.0.1:8000/health; echo ''; curl -s http://127.0.0.1:8000/v1/models | head -c 1000; echo ''")
