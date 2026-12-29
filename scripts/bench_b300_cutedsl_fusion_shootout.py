#!/usr/bin/env python3
"""
Complete Single-GPU B300 (SM103) Fused NVFP4 MoE Shootout (E=256, top_k=8, H=2048, I=512):
Compares ALL single-GPU FlashInfer Blackwell CuteDSL MoE paths under CUDA Graph:
  1. W4A4 swap_ab=True,  fused_finalize=False (current O3b baseline, untuned)
  2. W4A4 swap_ab=True,  fused_finalize=True  (untuned & AutoTuned!)
  3. W4A4 swap_ab=False, fused_finalize=True  (FC1+SwiGLU fused + FC2+Finalize fused, AutoTuned!)
  4. W4A16 swap_ab=True/False, fused_finalize=True (zero activation quant, AutoTuned!)
"""
import gc
import time
import torch
import flashinfer
from flashinfer import ActivationType, CuteDslMoEWrapper, fp4_quantize
from flashinfer.autotuner import autotune
from flashinfer.fused_moe import interleave_cute_dsl_moe_weights
from sglang.srt.layers.quantization.modelopt_quant import swizzle_blockscale

device = torch.device("cuda:0")
torch.manual_seed(42)

E, TOPK, H, I = 256, 8, 2048, 512
L2_FLUSH = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.float32, device=device)


def bench_graph(fn, warmup=5, iters=25, flush=True):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        run = g.replay
        cg = True
    except Exception:
        run = fn
        cg = False
    for _ in range(3):
        run()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        if flush:
            L2_FLUSH.zero_()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        run()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0)
    ts.sort()
    return sum(ts[len(ts) // 4 : 3 * len(ts) // 4]) / max(1, len(ts) // 2), cg


# Raw ModelOpt NVFP4 weights
w13_raw = torch.randint(0, 255, (E, 2 * I, H // 2), dtype=torch.uint8, device=device)
w2_raw = torch.randint(0, 255, (E, H, I // 2), dtype=torch.uint8, device=device)
w13_sf_raw = torch.ones((E, 2 * I, H // 16), dtype=torch.float8_e4m3fn, device=device)
w2_sf_raw = torch.ones((E, H, I // 16), dtype=torch.float8_e4m3fn, device=device)
a1_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
a2_scale = torch.full((E,), 1.0, dtype=torch.float32, device=device)
w1_alpha = torch.full((E,), 1e-4, dtype=torch.float32, device=device)
w2_alpha = torch.full((E,), 1e-4, dtype=torch.float32, device=device)

MS = [8, 64, 256, 1024, 2048, 8192, 14503]


def run_variant(tag, quant_mode, swap_ab, fused_finalize, do_autotune):
    print(f"\n=== {tag} ===", flush=True)
    try:
        # Prepare weights for this swap_ab mode (exact SGLang modelopt_quant.py pipeline)
        w13, w13_sf = interleave_cute_dsl_moe_weights(
            w13_raw.clone(), w13_sf_raw.clone(), swap_ab=swap_ab
        )
        w13, w13_sf = w13.contiguous(), swizzle_blockscale(w13_sf.contiguous())
        w2, w2_sf = w2_raw.clone().contiguous(), swizzle_blockscale(w2_sf_raw.clone().contiguous())
        wrapper = CuteDslMoEWrapper(
            num_experts=E,
            top_k=TOPK,
            hidden_size=H,
            intermediate_size=I,
            use_cuda_graph=True,
            max_num_tokens=16384,
            num_local_experts=E,
            local_expert_offset=0,
            output_dtype=torch.bfloat16,
            device="cuda:0",
            use_fused_finalize=fused_finalize,
            activation_type=ActivationType.Swiglu,
            quant_mode=quant_mode,
            swap_ab=swap_ab,
            enable_pdl=True,
        )

        for m in MS:
            x = torch.randn((m, H), dtype=torch.bfloat16, device=device)
            topk_ids = torch.randint(0, E, (m, TOPK), dtype=torch.int32, device=device)
            topk_weights = torch.full((m, TOPK), 1.0 / TOPK, dtype=torch.float32, device=device)

            def call():
                if quant_mode == "w4a4":
                    xf, xsf = fp4_quantize(x, a1_scale, sf_vec_size=16, is_sf_swizzled_layout=False)
                    xf = xf.reshape(m, H // 2)
                    xsf = xsf.view(torch.float8_e4m3fn).reshape(m, H // 16)
                    fc2_in = a2_scale
                else:
                    xf, xsf, fc2_in = x, None, None
                return wrapper.run(
                    x=xf, x_sf=xsf,
                    token_selected_experts=topk_ids,
                    token_final_scales=topk_weights,
                    w1_weight=w13, w1_weight_sf=w13_sf, w1_alpha=w1_alpha,
                    fc2_input_scale=fc2_in,
                    w2_weight=w2, w2_weight_sf=w2_sf, w2_alpha=w2_alpha,
                )

            if do_autotune:
                with autotune(True):
                    out = call()
            else:
                out = call()
            tc, cg = bench_graph(call, warmup=4, iters=20, flush=True)
            tw, _ = bench_graph(call, warmup=4, iters=20, flush=False)
            e_hit = E * (1.0 - (1.0 - TOPK / E) ** m)
            bw = (18.1194e9 / 40.0 * (e_hit / E) / (tc * 1e-6)) / 1e9
            tf = (m * (2.0133e9 / 40.0) / (tw * 1e-6)) / 1e12
            print(
                f"  M={m:5d} [CG={cg}]: cold={tc:6.1f}us warm={tw:6.1f}us (40L={tc*0.04:5.2f}ms) | "
                f"BW={bw:5.0f}GB/s ({bw/80:4.1f}%) | {tf:6.1f}TF ({tf/67.5:4.1f}%) nan={torch.isnan(out).any().item()}",
                flush=True,
            )
        del wrapper, w13, w13_sf, w2, w2_sf
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as e:
        import traceback
        print(f"  ERR: {e}", flush=True)
        traceback.print_exc()


run_variant("1_W4A4_swapAB=True_fusedFin=False_untuned (O3b base)", "w4a4", True, False, False)
run_variant("2_W4A4_swapAB=True_fusedFin=True_untuned",             "w4a4", True, True,  False)
run_variant("3_W4A4_swapAB=True_fusedFin=True_AUTOTUNED",           "w4a4", True, True,  True)
run_variant("4_W4A4_swapAB=False_fusedFin=True_AUTOTUNED (FusedAct+Fin)", "w4a4", False, True, True)
run_variant("5_W4A16_swapAB=False_fusedFin=True_AUTOTUNED",         "w4a16", False, True, True)
run_variant("6_W4A16_swapAB=True_fusedFin=True_AUTOTUNED",          "w4a16", True, True, True)
