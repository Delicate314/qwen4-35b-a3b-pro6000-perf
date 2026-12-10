#!/usr/bin/env python3
"""
Clean experiment runner on remote Colab pro6000 VM.
Stops existing vLLM, launches vLLM with specified flags/env, waits for /health,
logs startup summary (backends, KV cache size/blocks, warmup time, GPU memory),
runs /content/bench_vllm.py, and saves results + startup log.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request


def stop_vllm():
    subprocess.run("pkill -TERM -f 'vllm serve' || true", shell=True)
    for _ in range(25):
        out = subprocess.run(
            "nvidia-smi --query-compute-apps=pid --format=csv,noheader",
            shell=True, text=True, capture_output=True,
        ).stdout.strip()
        if not out:
            return
        time.sleep(1)
    subprocess.run("pkill -KILL -f 'vllm serve' || true; pkill -KILL -f 'VLLM::EngineCore' || true", shell=True)
    time.sleep(2)


def wait_health(proc: subprocess.Popen, timeout_s: int = 360) -> tuple[bool, float]:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            return False, time.time() - t0
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as r:
                if r.status == 200:
                    return True, time.time() - t0
        except Exception:
            pass
        time.sleep(2)
    return False, time.time() - t0


def parse_startup_log(log_path: str) -> dict:
    info = {
        "backends": [],
        "engram_config": "",
        "kv_cache_summary": "",
        "kv_blocks": "",
        "model_load": "",
        "init_engine": "",
        "warnings": [],
        "errors": [],
    }
    if not os.path.exists(log_path):
        return info
    with open(log_path, errors="replace") as f:
        for line in f:
            s = line.strip()
            if " | " in s and ("attention" in s or "linear" in s or "moe" in s):
                info["backends"].append(s)
            elif "Resolved Engram configuration:" in s:
                info["engram_config"] = s
            elif "GPU KV cache size:" in s:
                info["kv_cache_summary"] = s
            elif "Extended KV cache to" in s or "Available KV cache memory:" in s or "kv cache group sizes" in s:
                info["kv_blocks"] += s + "\n"
            elif "Model loading took" in s:
                info["model_load"] = s
            elif "init engine" in s:
                info["init_engine"] = s
            elif "WARNING" in s and "jit_monitor" in s:
                info["warnings"].append(s)
            elif "ERROR" in s or "Traceback" in s or "RuntimeError" in s or "ValueError" in s:
                info["errors"].append(s)
    info["errors"] = info["errors"][-15:]
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--args-file", required=True, help="JSON file with 'vllm_args' list and 'env' dict")
    ap.add_argument("--concurrencies", default="8,32,64,96,128,256")
    ap.add_argument("--prefill-lens", default="128,2048,8192")
    ap.add_argument("--skip-temp1", action="store_true")
    ap.add_argument("--quality-out", default="")
    ap.add_argument("--keep-running", action="store_true")
    ap.add_argument("--startup-timeout", type=int, default=360)
    args = ap.parse_args()

    with open(args.args_file) as f:
        cfg = json.load(f)

    os.makedirs("/content/results", exist_ok=True)
    log_path = f"/content/results/{args.tag}_vllm.log"
    out_json = f"/content/results/{args.tag}.json"

    print(f"=== [{args.tag}] Stopping previous vLLM ===", flush=True)
    stop_vllm()

    env = os.environ.copy()
    env["VLLM_ENGINE_READY_TIMEOUT_S"] = "3600"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    for k, v in cfg.get("env", {}).items():
        env[k] = str(v)

    vllm_cmd = [
        "vllm", "serve", "/content/models/qwen4-35b-a3b-fp8-abliterated",
        "--served-model-name", "qwen4-35b-a3b-fp8-abliterated",
        "--host", "0.0.0.0",
        "--port", "8000",
        "--trust-remote-code",
        "--tensor-parallel-size", "1",
    ] + cfg["vllm_args"]

    print(f"=== [{args.tag}] Launching vLLM ===", flush=True)
    print("CMD:", " ".join(vllm_cmd), flush=True)
    if cfg.get("env"):
        print("ENV:", cfg["env"], flush=True)

    log_f = open(log_path, "w")
    proc = subprocess.Popen(vllm_cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, start_new_session=True)

    healthy, boot_s = wait_health(proc, args.startup_timeout)
    if not healthy:
        print(f"=== [{args.tag}] FAILED TO START in {boot_s:.1f}s ===", flush=True)
        if proc.poll() is None:
            stop_vllm()
        log_f.close()
        startup_info = parse_startup_log(log_path)
        print("TAIL LOG:", flush=True)
        subprocess.run(f"tail -n 50 {log_path}", shell=True)
        with open(out_json, "w") as f:
            json.dump({"tag": args.tag, "status": "STARTUP_FAILED", "config": cfg, "startup": startup_info}, f, indent=2)
        sys.exit(1)

    print(f"=== [{args.tag}] vLLM healthy in {boot_s:.1f}s! Running benchmark... ===", flush=True)
    bench_cmd = [
        "python3", "/content/bench_vllm.py",
        "--tag", args.tag,
        "--concurrencies", args.concurrencies,
        "--prefill-lens", args.prefill_lens,
        "--output", out_json,
    ]
    if args.skip_temp1:
        bench_cmd.append("--skip-temp1")

    rc = subprocess.run(bench_cmd).returncode

    if args.quality_out and rc == 0:
        print(f"=== [{args.tag}] Running quality verification... ===", flush=True)
        subprocess.run(["python3", "/content/verify_quality.py", "--tag", args.tag, "--output", args.quality_out])

    # Augment JSON with config and startup diagnostics
    startup_info = parse_startup_log(log_path)
    if os.path.exists(out_json):
        with open(out_json) as f:
            data = json.load(f)
        data["status"] = "OK" if rc == 0 else f"BENCH_RC_{rc}"
        data["boot_time_s"] = round(boot_s, 1)
        data["config"] = cfg
        data["startup"] = startup_info
        with open(out_json, "w") as f:
            json.dump(data, f, indent=2)

    print(f"=== [{args.tag}] KV Summary: {startup_info['kv_cache_summary']} ===", flush=True)
    if not args.keep_running:
        stop_vllm()
    log_f.close()
    sys.exit(rc)


if __name__ == "__main__":
    main()
