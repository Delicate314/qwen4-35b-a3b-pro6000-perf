#!/usr/bin/env python3
"""
Stratified VideoIndex (Video-Index/Video-Index) Multimodal Benchmark for Qwen4-35B-A3B on SGLang.

Downloads a stratified subset of real .mp4 clips across all capability_groups from
HuggingFace (Video-Index/Video-Index), sends multimodal video/frames to the live
SGLang OpenAI-compatible server, and evaluates exact MCQ accuracy (with chance baseline).
"""
import argparse
import asyncio
import base64
import json
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import aiohttp
from datasets import load_dataset
from huggingface_hub import hf_hub_download

BASE_URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL_NAME = "qwen4-35b-a3b-fp8-abliterated"
LETTERS = "ABCDEFGHIJ"


def extract_choice(text: str, num_options: int) -> Optional[str]:
    if not text:
        return None
    valid = LETTERS[: max(2, num_options)]
    pat_cls = f"[{valid}]"
    boxed = re.findall(rf"\\boxed\{{\s*(?:\\text\{{)?\s*({pat_cls})\s*\}}?\s*\}}", text)
    if boxed:
        return boxed[-1].upper()
    for pat in [
        rf"(?:final\s+answer|correct\s+answer|answer)\s*(?:is|:)\s*\(?({pat_cls})\)?\b",
        rf"\*\*({pat_cls})\*\*",
        rf"(?:^|\n)\s*({pat_cls})\s*(?:\.|\)|$)",
    ]:
        m = re.findall(pat, text, flags=re.I)
        if m:
            return m[-1].upper()
    m = re.findall(rf"\b({pat_cls})\b", text[-120:])
    return m[-1].upper() if m else None


def extract_frames_b64(video_path: str, num_frames: int = 12, max_side: int = 448) -> List[str]:
    """Extract evenly spaced JPEG frames using cv2 (fallback ffmpeg) as base64 strings."""
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            raise RuntimeError("0 frames from cv2")
        n = min(num_frames, max(1, total))
        idxs = [int(round(i * (total - 1) / max(1, n - 1))) for i in range(n)]
        frames = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, img = cap.read()
            if not ok or img is None:
                continue
            h, w = img.shape[:2]
            scale = min(1.0, max_side / max(h, w))
            if scale < 1.0:
                img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            ok2, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok2:
                frames.append(base64.b64encode(buf.tobytes()).decode("ascii"))
        cap.release()
        if frames:
            return frames
    except Exception:
        pass

    # Fallback: ffmpeg
    with tempfile.TemporaryDirectory() as td:
        out_pat = os.path.join(td, "f_%03d.jpg")
        # Probe duration
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", video_path],
            capture_output=True, text=True,
        )
        try:
            dur = max(0.5, float(pr.stdout.strip()))
        except Exception:
            dur = 10.0
        fps = max(0.1, num_frames / dur)
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-i", video_path,
                "-vf", f"fps={fps:.4f},scale='min({max_side},iw)':-2",
                "-frames:v", str(num_frames), "-q:v", "4", out_pat,
            ],
            check=False,
        )
        files = sorted(f for f in os.listdir(td) if f.endswith(".jpg"))
        return [base64.b64encode(open(os.path.join(td, f), "rb").read()).decode("ascii") for f in files]


def download_video(rel_path: str, cache_dir: str) -> Optional[str]:
    try:
        return hf_hub_download(
            repo_id="Video-Index/Video-Index",
            repo_type="dataset",
            filename=rel_path,
            local_dir=cache_dir,
        )
    except Exception as e:
        print(f"  DL ERR {rel_path}: {e}", flush=True)
        return None


async def eval_one(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    row: Dict[str, Any],
    video_path: str,
    mode: str,
    num_frames: int,
    max_tokens: int,
    temperature: float,
) -> Dict[str, Any]:
    opts = row["options"]
    opt_lines = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
    text_prompt = (
        f"Watch this video carefully and answer the multiple-choice question.\n\n"
        f"Question: {row['question']}\n\nOptions:\n{opt_lines}\n\n"
        f"End your response with the single capital letter of the correct choice inside \\boxed{{}}, e.g. \\boxed{{A}}."
    )

    if mode == "video_url":
        content_blocks = [
            {"type": "video_url", "video_url": {"url": f"file://{video_path}"}},
            {"type": "text", "text": text_prompt},
        ]
    else:
        frames = extract_frames_b64(video_path, num_frames=num_frames)
        if not frames:
            return {"error": "NO_FRAMES", "content": "", "completion_tokens": 0, "finish_reason": None, "ttft_ms": 0.0}
        content_blocks = [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
            for b64 in frames
        ] + [{"type": "text", "text": text_prompt}]

    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": content_blocks}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    async with sem:
        t0 = time.perf_counter()
        ttft = None
        c_parts = []
        usage = {}
        finish_reason = None
        err = None
        try:
            async with session.post(BASE_URL, json=payload) as resp:
                if resp.status != 200:
                    err = f"HTTP {resp.status}: {(await resp.text())[:240]}"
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
        return {
            "content": "".join(c_parts),
            "completion_tokens": usage.get("completion_tokens", 0),
            "finish_reason": finish_reason,
            "ttft_ms": round((ttft or 0.0) * 1000.0, 1),
            "error": err,
        }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--num-frames", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--mode", choices=["auto", "video_url", "frames"], default="auto")
    ap.add_argument("--cache-dir", default="/content/videoindex_cache")
    ap.add_argument("--out", default="/content/eval_videoindex_nvfp4.json")
    args = ap.parse_args()

    ds = load_dataset("Video-Index/Video-Index", split="test")
    # Stratified sample across capability_group, preferring videos <= 120s for fast Colab eval
    by_grp: Dict[str, List[Dict[str, Any]]] = {}
    for row in ds:
        if float(row.get("duration_s") or 0) <= 180:
            by_grp.setdefault(row["capability_group"], []).append(row)
    selected = []
    groups = sorted(by_grp.keys())
    idx_map = {g: 0 for g in groups}
    while len(selected) < args.n:
        added = False
        for g in groups:
            if len(selected) >= args.n:
                break
            if idx_map[g] < len(by_grp[g]):
                selected.append(by_grp[g][idx_map[g]])
                idx_map[g] += 1
                added = True
        if not added:
            break

    print(f"=== VideoIndex: selected {len(selected)} items across {len(groups)} groups: {groups} ===", flush=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    t_dl = time.perf_counter()
    with ThreadPoolExecutor(max_workers=12) as ex:
        paths = list(ex.map(lambda r: download_video(r["video"], args.cache_dir), selected))
    valid_pairs = [(r, p) for r, p in zip(selected, paths) if p and os.path.exists(p)]
    print(f"Downloaded {len(valid_pairs)}/{len(selected)} videos in {time.perf_counter()-t_dl:.1f}s", flush=True)

    # Probe mode if auto: test video_url on first clip; fallback to frames if server rejects video_url
    mode = args.mode
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        if mode == "auto" and valid_pairs:
            probe_sem = asyncio.Semaphore(1)
            pr = await eval_one(session, probe_sem, valid_pairs[0][0], valid_pairs[0][1], "video_url", args.num_frames, 512, args.temperature)
            if not pr["error"]:
                mode = "video_url"
                print("PROBED MODE: native SGLang video_url works!", flush=True)
            else:
                mode = "frames"
                print(f"PROBED MODE: video_url failed ({pr['error'][:100]}), using {args.num_frames}-frame image_url!", flush=True)

        sem = asyncio.Semaphore(args.concurrency)
        t0 = time.perf_counter()
        done = 0

        async def _wrap(i, r, p):
            nonlocal done
            res = await eval_one(session, sem, r, p, mode, args.num_frames, args.max_tokens, args.temperature)
            done += 1
            if done % 15 == 0 or done == len(valid_pairs):
                print(f"  [VideoIndex] {done}/{len(valid_pairs)} done ({time.perf_counter()-t0:.1f}s)", flush=True)
            return i, r, res

        out_list = await asyncio.gather(*[_wrap(i, r, p) for i, (r, p) in enumerate(valid_pairs)])

    wall = time.perf_counter() - t0
    out_list.sort(key=lambda x: x[0])

    passed = 0
    errors = 0
    truncated = 0
    tot_tok = 0
    by_group_stats: Dict[str, List[int]] = {}
    records = []
    for i, row, res in out_list:
        gold = str(row["answer"]).strip().upper()
        pred = extract_choice(res["content"], len(row["options"]))
        ok = (pred == gold)
        if ok:
            passed += 1
        if res["error"]:
            errors += 1
        if res["finish_reason"] == "length":
            truncated += 1
        tot_tok += res["completion_tokens"]
        grp = row["capability_group_label"]
        st = by_group_stats.setdefault(grp, [0, 0])
        st[0] += int(ok)
        st[1] += 1
        records.append({
            "id": row["item_id"],
            "group": grp,
            "benchmark": row["benchmark"],
            "passed": ok,
            "pred": pred,
            "gold": gold,
            "completion_tokens": res["completion_tokens"],
            "finish_reason": res["finish_reason"],
            "ttft_ms": res["ttft_ms"],
            "error": res["error"],
        })

    n_valid = len(valid_pairs) - errors
    summary = {
        "benchmark": f"VideoIndex-Stratified-{len(valid_pairs)}",
        "mode": mode,
        "num_frames": args.num_frames if mode == "frames" else "native_video",
        "total": len(valid_pairs),
        "valid": n_valid,
        "passed": passed,
        "pass_at_1_pct": round(passed * 100.0 / max(1, len(valid_pairs)), 2),
        "pass_valid_pct": round(passed * 100.0 / max(1, n_valid), 2),
        "official_chart_pct": 52.9,
        "truncated": truncated,
        "errors": errors,
        "wall_time_s": round(wall, 2),
        "total_completion_tokens": tot_tok,
        "agg_throughput_tps": round(tot_tok / max(wall, 1e-6), 1),
        "by_group": {g: {"passed": v[0], "total": v[1], "pct": round(v[0]*100.0/max(1, v[1]), 1)} for g, v in sorted(by_group_stats.items())},
        "records": records,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(
        f">>> VideoIndex RESULT ({mode}): {passed}/{len(valid_pairs)} ({summary['pass_at_1_pct']:.2f}%) "
        f"[Official Chart: 52.9%] | err={errors} trunc={truncated} | wall={wall:.1f}s | by_group={summary['by_group']}",
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
