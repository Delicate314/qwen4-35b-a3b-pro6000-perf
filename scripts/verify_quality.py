#!/usr/bin/env python3
"""
Accuracy / numerical sanity & long-context recall verifier for Qwen4-35B-A3B configurations.
Checks:
  1. Exact deterministic math / logic / coding answers (temp=0)
  2. Multi-turn / 8K-token Needle-in-a-Haystack (NIAH) recall test (critical for GDN SSM state dtype!)
  3. Tool-calling & reasoning-parser output structure compatibility
"""
import argparse
import json
import time
import urllib.request

BASE_URL = "http://127.0.0.1:8000"
MODEL = "qwen4-35b-a3b-fp8-abliterated"


def chat(messages, max_tokens=512, tools=None):
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_tests(tag: str, output_path: str):
    results = {"tag": tag, "tests": []}

    # Test 1: Exact arithmetic & reasoning
    r1 = chat([{"role": "user", "content": "Compute (137 * 29) + (482 - 195). Reply with the final integer clearly."}], max_tokens=512)
    m1 = r1["choices"][0]["message"]
    txt1 = (m1.get("content") or "") + " " + (m1.get("reasoning_content") or m1.get("reasoning") or "")
    ok1 = "4260" in txt1
    results["tests"].append({"name": "math_exact_4260", "passed": ok1, "content": (m1.get("content") or "")[:200], "has_reasoning": bool(m1.get("reasoning_content") or m1.get("reasoning"))})

    # Test 2: Python coding correctness
    r2 = chat([{"role": "user", "content": "Write a concise Python function `is_prime(n: int) -> bool` and state the 10th prime number."}], max_tokens=512)
    m2 = r2["choices"][0]["message"]
    txt2 = (m2.get("content") or "")
    ok2 = ("def is_prime" in txt2) and ("29" in txt2)
    results["tests"].append({"name": "python_and_10th_prime_29", "passed": ok2, "content": txt2[:250]})

    # Test 3: 8K-token Needle-in-a-Haystack (tests GDN SSM state stability + QSA sparse indexer!)
    filler = (
        "The server rack telemetry reported normal thermal headroom across all PCIe switches, "
        "power distribution units, liquid cooling manifolds, and InfiniBand optical transceivers. "
    )
    needle = "CRITICAL SECRET PASSCODE FOR AUDIT STATION ALPHA-9 IS: COBALT-7394-QUARTZ."
    haystack = (filler * 180) + "\n" + needle + "\n" + (filler * 180)
    r3 = chat([{"role": "user", "content": f"{haystack}\n\nWhat is the exact CRITICAL SECRET PASSCODE FOR AUDIT STATION ALPHA-9? Reply with only the passcode."}], max_tokens=512)
    m3 = r3["choices"][0]["message"]
    txt3 = (m3.get("content") or "") + " " + (m3.get("reasoning_content") or m3.get("reasoning") or "")
    ok3 = "COBALT-7394-QUARTZ" in txt3
    results["tests"].append({
        "name": "niah_8k_recall",
        "passed": ok3,
        "prompt_tokens": r3.get("usage", {}).get("prompt_tokens"),
        "content": (m3.get("content") or "")[:200],
    })

    # Test 4: Tool calling parser check
    tools = [{
        "type": "function",
        "function": {
            "name": "get_gpu_temp",
            "description": "Get GPU temperature by device id",
            "parameters": {
                "type": "object",
                "properties": {"gpu_id": {"type": "integer"}},
                "required": ["gpu_id"],
            },
        },
    }]
    r4 = chat([{"role": "user", "content": "Check the temperature of GPU 0 using the available tool."}], max_tokens=512, tools=tools)
    m4 = r4["choices"][0]["message"]
    tcalls = m4.get("tool_calls") or []
    ok4 = len(tcalls) > 0 and tcalls[0]["function"]["name"] == "get_gpu_temp"
    results["tests"].append({"name": "tool_call_qwen4", "passed": ok4, "tool_calls": tcalls})

    passed = sum(1 for t in results["tests"] if t["passed"])
    results["summary"] = f"{passed}/{len(results['tests'])} passed"
    print(f"[{tag}] Quality check: {results['summary']}")
    for t in results["tests"]:
        print(f"  - {t['name']}: {'PASS' if t['passed'] else 'FAIL'} | {str(t.get('content', t.get('tool_calls', '')))[:120]}")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    run_tests(args.tag, args.output)
