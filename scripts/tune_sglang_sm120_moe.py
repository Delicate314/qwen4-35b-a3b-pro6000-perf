{
  "nbformat": 4,
  "nbformat_minor": 5,
  "metadata": {
    "jupytext": {
      "notebook_metadata_filter": "-all",
      "cell_metadata_filter": "-all",
      "text_representation": {
        "extension": ".py",
        "format_name": "light"
      }
    },
    "kernelspec": {
      "name": "python3",
      "language": "python",
      "display_name": "Python 3 (ipykernel)"
    }
  },
  "cells": [
    {
      "id": "1d838ec3",
      "cell_type": "code",
      "metadata": {
        "lines_to_next_cell": 0
      },
      "execution_count": null,
      "source": "",
      "outputs": []
    },
    {
      "id": "4a9e37a0",
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "source": "import itertools, json, os, time\nimport torch\nimport triton.language as tl\nfrom sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe as fm\nfrom sglang.kernels.ops.moe.fused_moe_triton_kernels import invoke_fused_moe_kernel",
      "outputs": []
    },
    {
      "id": "91e5543a",
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "source": "torch.manual_seed(0)\ndevice = \"cuda\"\nE, N, K, topk = 256, 512, 2048, 8\nblock_shape = [128, 128]",
      "outputs": []
    },
    {
      "id": "5091c680",
      "cell_type": "code",
      "metadata": {
        "lines_to_next_cell": 1
      },
      "execution_count": null,
      "source": "w1 = torch.randn(E, 2 * N, K, device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)\nw2 = torch.randn(E, K, N, device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)\nw1_s = torch.ones(E, (2 * N) // 128, K // 128, device=device, dtype=torch.float32) * 0.01\nw2_s = torch.ones(E, K // 128, N // 128, device=device, dtype=torch.float32) * 0.01",
      "outputs": []
    },
    {
      "id": "d3fdcfb1",
      "cell_type": "code",
      "metadata": {
        "lines_to_next_cell": 1
      },
      "execution_count": null,
      "source": "def bench_single_gemm(M, w, w_s, cfg, is_down=False):\n    N_out, K_in = w.shape[1], w.shape[2]\n    rows = M * (topk if is_down else 1)\n    xq = torch.randn(rows, K_in, device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)\n    xs = torch.ones((rows, K_in // 128), device=device, dtype=torch.float32) * 0.01\n    topk_ids = torch.randint(0, E, (M, topk), device=device, dtype=torch.int32)\n    topk_weights = torch.softmax(torch.randn(M, topk, device=device, dtype=torch.float32), dim=-1)\n    sorted_token_ids, expert_ids, num_tokens_post_padded = fm.moe_align_block_size(\n        topk_ids, cfg[\"BLOCK_SIZE_M\"], E\n    )\n    out = torch.empty((M, topk, N_out), device=device, dtype=torch.bfloat16)\n    def run():\n        invoke_fused_moe_kernel(\n            xq, w, None, out, xs, w_s, None,\n            topk_weights, topk_ids,\n            sorted_token_ids, expert_ids, num_tokens_post_padded,\n            mul_routed_weight=is_down, top_k=1 if is_down else topk,\n            config=cfg, compute_type=tl.bfloat16,\n            use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False,\n            use_int4_w4a16=False, per_channel_quant=False, block_shape=block_shape,\n        )\n    run()\n    torch.cuda.synchronize()\n    iters = 30 if M <= 64 else 10\n    s_ev = torch.cuda.Event(enable_timing=True)\n    e_ev = torch.cuda.Event(enable_timing=True)\n    s_ev.record()\n    for _ in range(iters):\n        run()\n    e_ev.record()\n    torch.cuda.synchronize()\n    return s_ev.elapsed_time(e_ev) * 1000.0 / iters",
      "outputs": []
    },
    {
      "id": "55e6f793",
      "cell_type": "code",
      "metadata": {
        "lines_to_next_cell": 1
      },
      "execution_count": null,
      "source": "print(\"=== SGLang Default Fallback Baseline ===\", flush=True)\nfor M in [1, 8, 16, 32, 64, 128]:\n    def_cfg = {\"BLOCK_SIZE_M\": 16, \"BLOCK_SIZE_N\": 64, \"BLOCK_SIZE_K\": 128, \"GROUP_SIZE_M\": 1, \"num_warps\": 4, \"num_stages\": 4}\n    tu = bench_single_gemm(M, w1, w1_s, def_cfg, is_down=False)\n    td = bench_single_gemm(M, w2, w2_s, def_cfg, is_down=True)\n    print(f\"  DEFAULT M={M:>4}: up={tu:6.1f}us + down={td:6.1f}us = {tu+td:6.1f}us/L ({(tu+td)*40/1000:.2f} ms/40L)\", flush=True)",
      "outputs": []
    },
    {
      "id": "01bca6fa",
      "cell_type": "code",
      "metadata": {
        "lines_to_next_cell": 1
      },
      "execution_count": null,
      "source": "def candidates_for(M):\n    bms = [16, 32] if M <= 128 else [16, 32, 64]\n    bns = [64, 128] if M <= 128 else [64, 128, 256]\n    bks = [128]\n    gms = [1, 8, 16, 32]\n    warps = [4, 8]\n    stages = [2, 3, 4]\n    out = []\n    for bm, bn, bk, gm, nw, ns in itertools.product(bms, bns, bks, gms, warps, stages):\n        if (bm * bk + bn * bk) * ns > 92 * 1024:\n            continue\n        out.append({\"BLOCK_SIZE_M\": bm, \"BLOCK_SIZE_N\": bn, \"BLOCK_SIZE_K\": bk, \"GROUP_SIZE_M\": gm, \"num_warps\": nw, \"num_stages\": ns})\n    return out",
      "outputs": []
    },
    {
      "id": "326ef44c",
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "source": "Ms = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096]\nbest_up, best_down = {}, {}\nfor M in Ms:\n    cands = candidates_for(M)\n    bu_t, bu_c = 1e9, None\n    bd_t, bd_c = 1e9, None\n    for cfg in cands:\n        try:\n            tu = bench_single_gemm(M, w1, w1_s, cfg, is_down=False)\n            if tu < bu_t:\n                bu_t, bu_c = tu, cfg\n        except Exception:\n            pass\n        try:\n            td = bench_single_gemm(M, w2, w2_s, cfg, is_down=True)\n            if td < bd_t:\n                bd_t, bd_c = td, cfg\n        except Exception:\n            pass\n    best_up[str(M)] = bu_c\n    best_down[str(M)] = bd_c\n    print(f\"  TUNED   M={M:>4}: up={bu_t:6.1f}us + down={bd_t:6.1f}us = {bu_t+bd_t:6.1f}us/L ({(bu_t+bd_t)*40/1000:.2f} ms/40L) | up={bu_c} | dn={bd_c}\", flush=True)",
      "outputs": []
    },
    {
      "id": "f20f0d13",
      "cell_type": "code",
      "metadata": {},
      "execution_count": null,
      "source": "sgl_dir = \"/content/sglang_src/python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0\"\np_up = os.path.join(sgl_dir, \"E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8,block_shape=[128, 128].json\")\np_dn = os.path.join(sgl_dir, \"E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8,block_shape=[128, 128]_down.json\")\nwith open(p_up, \"w\") as f:\n    json.dump(best_up, f, indent=2)\nwith open(p_dn, \"w\") as f:\n    json.dump(best_down, f, indent=2)\nprint(\"SAVED_OK\", p_up, p_dn, flush=True)",
      "outputs": []
    }
  ]
}