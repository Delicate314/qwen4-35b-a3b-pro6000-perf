#!/usr/bin/env python3
"""
Standard Coding & Math Benchmark Suite for Qwen4-35B-A3B on SGLang / vLLM.

Evaluates:
  Coding (real isolated subprocess unit-test execution, Pass@1):
    - HumanEval      (openai/openai_humaneval, full 164 problems)
    - MBPP-Sanitized (google-research-datasets/mbpp sanitized/test, full 257 problems)
  Math & Competition Reasoning (balanced \\boxed{} + SymPy equivalence, Pass@1):
    - GSM8K          (openai/gsm8k main/test, configurable N, default 200)
    - MATH-500       (HuggingFaceH4/MATH-500 test, full 500 or stratified N)
    - AIME 2025      (math-ai/aime25 test, full 30 problems)
    - AIME 2026      (math-ai/aime26 test, full 30 problems)

Uses Qwen4 official thinking sampling defaults:
  temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0
"""
import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
import sympy
from datasets import load_dataset
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

BASE_URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL_NAME = "qwen4-35b-a3b-fp8-abliterated"
TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)


# ---------------------------------------------------------------------------
# Code extraction & isolated subprocess execution
# ---------------------------------------------------------------------------

def extract_python_code(text: str, entry_point: Optional[str] = None) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        if entry_point:
            # Prefer last block defining entry_point
            for b in reversed(blocks):
                if re.search(rf"\bdef\s+{re.escape(entry_point)}\b", b):
                    return b.strip()
        return blocks[-1].strip()
    # Fallback: raw text if it looks like python
    if "def " in text:
        idx = text.find("def ")
        return text[idx:].strip()
    return text.strip()


def _exec_python_script(script: str, timeout: float = 6.0) -> Tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(script)
        tmp_path = f.name
    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            text=True,
        )
        if proc.returncode == 0:
            return True, "PASS"
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        return False, (err[-1][:180] if err else f"rc={proc.returncode}")
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    except Exception as e:
        return False, f"EXEC_ERR: {e}"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def grade_humaneval(prompt: str, entry_point: str, test_code: str, content: str) -> Tuple[bool, str]:
    code = extract_python_code(content, entry_point=entry_point)
    if not code:
        return False, "NO_CODE"
    if re.search(rf"\bdef\s+{re.escape(entry_point)}\b", code):
        # Keep top-level imports/helpers from prompt without duplicating def
        header_lines = []
        for line in prompt.splitlines():
            if line.startswith(f"def {entry_point}"):
                break
            header_lines.append(line)
        full_src = "\n".join(header_lines) + "\n\n" + code
    else:
        # Model emitted only function body
        if not code.startswith((" ", "\t")):
            code = "\n".join("    " + l if l.strip() else "" for l in code.splitlines())
        full_src = prompt + "\n" + code
    script = f"{full_src}\n\n{test_code}\n\ncheck({entry_point})\n"
    return _exec_python_script(script, timeout=6.0)


def grade_mbpp(test_imports: List[str], test_list: List[str], content: str) -> Tuple[bool, str]:
    code = extract_python_code(content)
    if not code:
        return False, "NO_CODE"
    imp = "\n".join(test_imports or [])
    tests = "\n".join(test_list or [])
    script = f"{imp}\n\n{code}\n\n{tests}\n"
    return _exec_python_script(script, timeout=6.0)


# ---------------------------------------------------------------------------
# Math answer extraction & equivalence grading
# ---------------------------------------------------------------------------

def extract_last_boxed(text: str) -> Optional[str]:
    if not text:
        return None
    matches = []
    idx = 0
    while True:
        pos = text.find(r"\boxed{", idx)
        if pos == -1:
            pos = text.find(r"\fbox{", idx)
            if pos == -1:
                break
            start = pos + 6
        else:
            start = pos + 7
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            matches.append(text[start : i - 1].strip())
            idx = i
        else:
            break
    if matches:
        return matches[-1]
    # Fallback: "FINAL: ..." or last number
    m = re.search(r"(?:final\s+answer|answer)\s*(?:is|:)\s*([^\n.]+)", text, re.I)
    if m:
        return m.group(1).strip()
    return None


def _clean_latex(s: str) -> str:
    s = s.strip()
    # Strip surrounding $ or \( \)
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = re.sub(r"^\\\(|\\\)$", "", s).strip()
    # Strip \text{...}, \mathrm{...}, \textbf{...}, \mbox{...}
    for cmd in (r"\\text", r"\\mathrm", r"\\textbf", r"\\mathbf", r"\\mbox", r"\\operatorname"):
        s = re.sub(cmd + r"\{([^{}]*)\}", r"\1", s)
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\!", "").replace(r"\,", "").replace(r"\;", "").replace(r"\:", "").replace(r"\ ", " ")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac").replace(r"\cfrac", r"\frac")
    s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace("×", "*").replace("−", "-")
    s = s.replace(r"\%", "%").replace(r"\$", "")
    s = s.replace(r"\circ", "").replace("°", "")
    # Remove trailing units / period
    s = s.rstrip(".")
    # Remove thousands commas inside numbers like 42,373 -> 42373
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    # Remove leading "x = " if RHS is simple and gold doesn't have "="
    return s.strip()


def _latex_to_sympy_str(s: str) -> str:
    s = _clean_latex(s)
    # Handle \frac{a}{b} (iteratively for nested fracs)
    for _ in range(6):
        pos = s.find(r"\frac{")
        if pos == -1:
            break
        # parse first {...}
        i = pos + 6
        d = 1
        while i < len(s) and d > 0:
            if s[i] == "{": d += 1
            elif s[i] == "}": d -= 1
            i += 1
        num = s[pos + 6 : i - 1]
        if i < len(s) and s[i] == "{":
            j = i + 1
            d = 1
            while j < len(s) and d > 0:
                if s[j] == "{": d += 1
                elif s[j] == "}": d -= 1
                j += 1
            den = s[i + 1 : j - 1]
            s = s[:pos] + f"(({num})/({den}))" + s[j:]
        else:
            break
    # Handle \frac12 shorthand
    s = re.sub(r"\\frac(\d)(\d)", r"((\1)/(\2))", s)
    # Handle \sqrt[n]{x} and \sqrt{x}
    s = re.sub(r"\\sqrt\[([^\]]+)\]\{([^{}]+)\}", r"((\2)**(1/(\1)))", s)
    for _ in range(4):
        pos = s.find(r"\sqrt{")
        if pos == -1:
            break
        i = pos + 6
        d = 1
        while i < len(s) and d > 0:
            if s[i] == "{": d += 1
            elif s[i] == "}": d -= 1
            i += 1
        inner = s[pos + 6 : i - 1]
        s = s[:pos] + f"sqrt({inner})" + s[i:]
    s = re.sub(r"\\sqrt(\d)", r"sqrt(\1)", s)
    s = s.replace(r"\pi", "pi").replace(r"\infty", "oo")
    s = s.replace("{", "(").replace("}", ")")
    s = s.replace("^", "**")
    return s


def _try_sympy(s: str):
    try:
        expr_s = _latex_to_sympy_str(s)
        return parse_expr(expr_s, transformations=TRANSFORMS, local_dict={"pi": sympy.pi, "sqrt": sympy.sqrt, "oo": sympy.oo, "i": sympy.I, "I": sympy.I, "e": sympy.E})
    except Exception:
        return None


def math_equal(pred: Optional[str], gold: str, is_integer_only: bool = False) -> bool:
    if pred is None:
        return False
    p = _clean_latex(str(pred))
    g = _clean_latex(str(gold))
    if not p:
        return False
    # Strip "x = " prefix on pred if gold lacks "="
    if "=" in p and "=" not in g:
        p = p.split("=")[-1].strip()
    if p == g:
        return True
    if p.replace(" ", "").lower() == g.replace(" ", "").lower():
        return True
    # Strip trailing % if both or one has %
    if p.endswith("%") and not g.endswith("%"):
        p_no = p[:-1].strip()
        if p_no == g:
            return True
    if g.endswith("%") and not p.endswith("%"):
        g_no = g[:-1].strip()
        if p == g_no:
            return True
    if is_integer_only:
        # e.g. AIME 000..999
        mp = re.findall(r"-?\d+", p)
        mg = re.findall(r"-?\d+", g)
        if mp and mg:
            try:
                return int(mp[-1]) == int(mg[-1])
            except ValueError:
                pass
    # Handle comma-separated lists / tuples like "(1, 2)" or "1, 2"
    if "," in g and "," in p:
        p_parts = [x.strip() for x in p.strip("()[]").split(",")]
        g_parts = [x.strip() for x in g.strip("()[]").split(",")]
        if len(p_parts) == len(g_parts) and all(math_equal(a, b) for a, b in zip(p_parts, g_parts)):
            return True
    # SymPy symbolic & numeric equivalence
    ep = _try_sympy(p)
    eg = _try_sympy(g)
    if ep is not None and eg is not None:
        try:
            diff = sympy.simplify(ep - eg)
            if diff == 0:
                return True
        except Exception:
            pass
        try:
            vp = complex(ep.evalf())
            vg = complex(eg.evalf())
            if abs(vp - vg) <= 1e-5 * max(1.0, abs(vg)):
                return True
        except Exception:
            pass
    return False


def grade_gsm8k(gold_answer_field: str, content: str) -> Tuple[bool, str, str]:
    # Official GSM8K gold ends with "#### <num>"
    m = re.search(r"####\s*(.+)", gold_answer_field)
    gold = m.group(1).strip() if m else gold_answer_field.strip()
    pred = extract_last_boxed(content)
    if pred is None and content:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", content)
        pred = nums[-1] if nums else None
    ok = math_equal(pred, gold)
    return ok, str(pred), gold


def grade_math(gold: str, content: str, is_integer_only: bool = False) -> Tuple[bool, str, str]:
    pred = extract_last_boxed(content)
    if pred is None and is_integer_only and content:
        nums = re.findall(r"\b\d{1,4}\b", content)
        pred = nums[-1] if nums else None
    ok = math_equal(pred, str(gold), is_integer_only=is_integer_only)
    return ok, str(pred), str(gold)


# ---------------------------------------------------------------------------
# Async OpenAI-compatible client runner
# ---------------------------------------------------------------------------

async def query_one(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> Dict[str, Any]:
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    async with sem:
        t0 = time.perf_counter()
        ttft = None
        c_parts, r_parts = [], []
        usage = {}
        finish_reason = None
        err = None
        try:
            async with session.post(BASE_URL, json=payload) as resp:
                if resp.status != 200:
                    err = f"HTTP {resp.status}: {(await resp.text())[:200]}"
                else:
                    async for raw in resp.content:
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data: "):
                            continue
                        body = line[6:]
                        if body == "[DONE]":
                            break
                        obj = json.loads(body)
                        ch = obj.get("choices") or []
                        if ch:
                            d = ch[0].get("delta") or {}
                            r = d.get("reasoning_content") or d.get("reasoning") or ""
                            c = d.get("content") or ""
                            if r:
                                r_parts.append(r)
                            if c:
                                c_parts.append(c)
                            if ttft is None and (r or c):
                                ttft = time.perf_counter() - t0
                            if ch[0].get("finish_reason"):
                                finish_reason = ch[0]["finish_reason"]
                        if obj.get("usage"):
                            usage = obj["usage"]
        except Exception as e:
            err = str(e)
        wall = time.perf_counter() - t0
        comp = usage.get("completion_tokens", 0)
        dec_s = max(wall - (ttft or 0.0), 1e-6)
        return {
            "content": "".join(c_parts),
            "reasoning_len": len("".join(r_parts)),
            "completion_tokens": comp,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "finish_reason": finish_reason,
            "ttft_ms": round((ttft or 0.0) * 1000.0, 1),
            "wall_s": round(wall, 3),
            "req_decode_tps": round(comp / dec_s, 1) if comp > 0 else 0.0,
            "error": err,
        }


async def run_benchmark(
    name: str,
    items: List[Dict[str, Any]],
    concurrency: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> Dict[str, Any]:
    print(f"\n=== RUNNING {name} (n={len(items)}, C={concurrency}, max_tokens={max_tokens}, T={temperature}) ===", flush=True)
    sem = asyncio.Semaphore(concurrency)
    timeout = aiohttp.ClientTimeout(total=1200)
    t_start = time.perf_counter()
    completed = 0

    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def _wrap(idx, item):
            nonlocal completed
            res = await query_one(session, sem, item["messages"], max_tokens, temperature, top_p, top_k)
            completed += 1
            if completed % max(1, len(items) // 5) == 0 or completed == len(items):
                elapsed = time.perf_counter() - t_start
                print(f"  [{name}] {completed}/{len(items)} done ({elapsed:.1f}s)", flush=True)
            return idx, res

        raw_results = await asyncio.gather(*[_wrap(i, it) for i, it in enumerate(items)])

    wall_total = time.perf_counter() - t_start
    raw_results.sort(key=lambda x: x[0])

    # Grade all results
    records = []
    passed = 0
    truncated = 0
    errors = 0
    tot_comp = 0
    comp_list = []
    ttft_list = []
    req_tps_list = []

    for idx, res in raw_results:
        item = items[idx]
        if res["error"]:
            errors += 1
        if res["finish_reason"] == "length":
            truncated += 1
        tot_comp += res["completion_tokens"]
        comp_list.append(res["completion_tokens"])
        ttft_list.append(res["ttft_ms"])
        req_tps_list.append(res["req_decode_tps"])

        kind = item["kind"]
        if kind == "humaneval":
            ok, detail = grade_humaneval(item["prompt"], item["entry_point"], item["test"], res["content"])
        elif kind == "mbpp":
            ok, detail = grade_mbpp(item["test_imports"], item["test_list"], res["content"])
        elif kind == "gsm8k":
            ok, pred, gold = grade_gsm8k(item["gold"], res["content"])
            detail = f"pred={pred} gold={gold}"
        elif kind == "math":
            ok, pred, gold = grade_math(item["gold"], res["content"], is_integer_only=item.get("integer_only", False))
            detail = f"pred={pred} gold={gold}"
        else:
            ok, detail = False, "UNKNOWN"

        if ok:
            passed += 1
        records.append({
            "id": item["id"],
            "passed": ok,
            "detail": detail,
            "completion_tokens": res["completion_tokens"],
            "finish_reason": res["finish_reason"],
            "ttft_ms": res["ttft_ms"],
            "req_decode_tps": res["req_decode_tps"],
            "error": res["error"],
            "meta": item.get("meta", {}),
            "content_tail": "" if ok else (res["content"][-260:] if res["content"] else ""),
        })

    comp_sorted = sorted(comp_list)
    summary = {
        "benchmark": name,
        "total": len(items),
        "passed": passed,
        "pass_at_1_pct": round(passed * 100.0 / max(1, len(items)), 2),
        "truncated": truncated,
        "errors": errors,
        "concurrency": concurrency,
        "max_tokens": max_tokens,
        "sampling": {"temperature": temperature, "top_p": top_p, "top_k": top_k},
        "wall_time_s": round(wall_total, 2),
        "total_completion_tokens": tot_comp,
        "agg_throughput_tps": round(tot_comp / max(wall_total, 1e-6), 1),
        "avg_output_tokens": round(tot_comp / max(1, len(items)), 1),
        "median_output_tokens": comp_sorted[len(comp_sorted) // 2] if comp_sorted else 0,
        "avg_ttft_ms": round(sum(ttft_list) / max(1, len(ttft_list)), 1),
        "avg_req_decode_tps": round(sum(req_tps_list) / max(1, len(req_tps_list)), 1),
        "records": records,
    }
    print(
        f">>> {name} RESULT: Pass@1 = {passed}/{len(items)} ({summary['pass_at_1_pct']:.2f}%) | "
        f"truncated={truncated} err={errors} | wall={wall_total:.1f}s | "
        f"agg={summary['agg_throughput_tps']:.1f} tok/s | avg_tok={summary['avg_output_tokens']:.0f}",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Dataset builders
# ---------------------------------------------------------------------------

def build_humaneval() -> List[Dict[str, Any]]:
    ds = load_dataset("openai/openai_humaneval", split="test")
    items = []
    for row in ds:
        items.append({
            "id": row["task_id"],
            "kind": "humaneval",
            "prompt": row["prompt"],
            "entry_point": row["entry_point"],
            "test": row["test"],
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Complete the following Python function. Provide the complete, self-contained "
                        "Python implementation (including all necessary imports and the function signature) "
                        "inside a single ```python code block.\n\n```python\n"
                        + row["prompt"]
                        + "\n```"
                    ),
                }
            ],
        })
    return items


def build_mbpp() -> List[Dict[str, Any]]:
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    items = []
    for row in ds:
        # Standard MBPP prompt includes the first assert so the exact function name & signature are unambiguous
        first_test = row["test_list"][0] if row["test_list"] else ""
        items.append({
            "id": f"MBPP/{row['task_id']}",
            "kind": "mbpp",
            "test_imports": row.get("test_imports") or [],
            "test_list": row["test_list"],
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Write a Python function to solve the following problem:\n{row['prompt']}\n\n"
                        f"Your code must pass this example test:\n```python\n{first_test}\n```\n\n"
                        "Provide only the clean, self-contained Python implementation inside a single ```python code block."
                    ),
                }
            ],
        })
    return items


def build_gsm8k(limit: int = 200) -> List[Dict[str, Any]]:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    items = []
    for i, row in enumerate(ds):
        if limit and i >= limit:
            break
        items.append({
            "id": f"GSM8K/{i}",
            "kind": "gsm8k",
            "gold": row["answer"],
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Solve the following math problem step by step. "
                        f"Put your final numerical answer inside \\boxed{{}}.\n\n{row['question']}"
                    ),
                }
            ],
        })
    return items


def build_math500(limit: int = 200) -> List[Dict[str, Any]]:
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = list(ds)
    if limit and limit < len(rows):
        # Stratified sample across levels 1..5
        by_lvl: Dict[int, List[Any]] = {}
        for r in rows:
            by_lvl.setdefault(int(r.get("level", 0)), []).append(r)
        picked = []
        per_lvl = max(1, limit // max(1, len(by_lvl)))
        for lvl in sorted(by_lvl):
            picked.extend(by_lvl[lvl][:per_lvl])
        rows = picked[:limit]
    items = []
    for i, row in enumerate(rows):
        items.append({
            "id": row.get("unique_id", f"MATH500/{i}"),
            "kind": "math",
            "gold": row["answer"],
            "integer_only": False,
            "meta": {"level": row.get("level"), "subject": row.get("subject")},
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Solve the following mathematics problem carefully. "
                        "Put your final simplified answer inside \\boxed{}.\n\n"
                        + row["problem"]
                    ),
                }
            ],
        })
    return items


def build_aime(dataset_name: str, tag: str) -> List[Dict[str, Any]]:
    ds = load_dataset(dataset_name, split="test")
    items = []
    for i, row in enumerate(ds):
        prob = row.get("problem") or row.get("question") or ""
        ans = str(row.get("answer") or "").strip()
        items.append({
            "id": f"{tag}/{row.get('id', i+1)}",
            "kind": "math",
            "gold": ans,
            "integer_only": True,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Solve the following AIME competition math problem. "
                        "The answer is an integer from 0 to 999. "
                        "Put your final integer answer inside \\boxed{}.\n\n"
                        + prob
                    ),
                }
            ],
        })
    return items


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmarks", default="humaneval,mbpp,gsm8k,math500,aime25,aime26")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--gsm8k-n", type=int, default=200)
    ap.add_argument("--math500-n", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--out", default="/content/eval_nvfp4_suite.json")
    args = ap.parse_args()

    wanted = [b.strip().lower() for b in args.benchmarks.split(",") if b.strip()]
    results = {}

    for b in wanted:
        if b == "humaneval":
            items = build_humaneval()
            res = await run_benchmark("HumanEval", items, args.concurrency, 8192, args.temperature, args.top_p, args.top_k)
        elif b == "mbpp":
            items = build_mbpp()
            res = await run_benchmark("MBPP-Sanitized", items, args.concurrency, 8192, args.temperature, args.top_p, args.top_k)
        elif b == "gsm8k":
            items = build_gsm8k(args.gsm8k_n)
            res = await run_benchmark(f"GSM8K-{len(items)}", items, args.concurrency, 8192, args.temperature, args.top_p, args.top_k)
        elif b == "math500":
            items = build_math500(args.math500_n)
            res = await run_benchmark(f"MATH-500-{len(items)}", items, args.concurrency, 16384, args.temperature, args.top_p, args.top_k)
        elif b == "aime25":
            items = build_aime("math-ai/aime25", "AIME25")
            res = await run_benchmark("AIME-2025", items, min(args.concurrency, 16), 32768, args.temperature, args.top_p, args.top_k)
        elif b == "aime26":
            items = build_aime("math-ai/aime26", "AIME26")
            res = await run_benchmark("AIME-2026", items, min(args.concurrency, 16), 32768, args.temperature, args.top_p, args.top_k)
        else:
            print(f"Unknown benchmark: {b}")
            continue
        results[b] = res
        # Save incrementally after each benchmark!
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model": "RadixArk/Qwen4-35B-A3B-NVFP4 (Marlin W4A16 + GPU PLE + DFlash2)",
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                    "sampling": {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k},
                    "benchmarks": results,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

    print("\n================ FINAL SCORECARD ================")
    for b, r in results.items():
        print(
            f"  {r['benchmark']:18s} | Pass@1: {r['passed']:3d}/{r['total']:3d} ({r['pass_at_1_pct']:6.2f}%) | "
            f"trunc={r['truncated']:2d} | agg={r['agg_throughput_tps']:6.1f} tok/s | avg_tok={r['avg_output_tokens']:6.0f} | wall={r['wall_time_s']:5.1f}s"
        )


if __name__ == "__main__":
    asyncio.run(main())
