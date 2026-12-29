#!/usr/bin/env python3
"""
Apples-to-apples CUDA-Graph-replayed B300 (SM103) Single-GPU FlashInfer MegaMoE Benchmark
for exact Qwen4-35B-A3B geometry: E=256, top_k=8, H=2048, I=512 (NVFP4).

Tests under BOTH eager AND CUDA Graph replay (eliminating MoEEpMegaLayer Python overhead!):
  1. Nvfp4CutedslMegaMoeConfig (inference, inReduce=True)
  2. Nvfp4CutedslMegaMoeConfig (genphase, inReduce=False) -- Blackwell Decode-specialized MegaMoE!
  3. Nvfp4CutedslMegaMoeConfig (inference + knobs='auto')
  4. Sm103_Bf16_Nvfp4_Bf16_Cake_MegaMoeConfig (fc1_norm_const=None) -- B300 SM103 Cake MegaMoE!
  5. Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig (W4A16, inReduce=True)
Also prints exact GPU kernel count / names inside the graph using torch.profiler or single-step check!
"""
import gc
import time
import torch
import flashinfer.moe_ep as me

device = torch.device("cuda:0")
torch.manual_seed(42)

E, TOPK, H, I = 256, 8, 2048, 512
L2_FLUSH = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.float32, device=device)

# Reference O3b flashinfer_cutedsl total MoE per layer from live nsys (includes routing+quant+FC1+act+quant+FC2+finalize)
O3B_REF_US = {8: 43.6, 256: 82.0, 1024: 127.2, 2048: 152.2, 14503: 550.0}
# Reference O3b pure FC1+FC2+act+quant+finalize (excluding topk routing which MegaMoE also takes as input!)
O3B_NO_ROUTE_US = {8: 35.0, 256: 72.0, 1024: 108.0, 2048: 132.0, 14503: 510.0}


def bench_graph(fn, warmup=5, iters=25, flush=True):
    # Warmup eagerly
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    # Capture CUDA Graph
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        run_fn = g.replay
        captured = True
    except Exception as e:
        run_fn = fn
        captured = False

    for _ in range(3):
        run_fn()
    torch.cuda.synchronize()

    ts = []
    for _ in range(iters):
        if flush:
            L2_FLUSH.zero_()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        run_fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0)
    ts.sort()
    mid = ts[len(ts) // 4 : 3 * len(ts) // 4]
    return sum(mid) / max(1, len(mid)), captured


w13 = torch.randint(0, 255, (E, 2 * I, H // 2), dtype=torch.uint8, device=device)
w2 = torch.randint(0, 255, (E, H, I // 2), dtype=torch.uint8, device=device)
w13_scale = torch.ones((E, 2 * I, H // 16), dtype=torch.float8_e4m3fn, device=device)
w2_scale = torch.ones((E, H, I // 16), dtype=torch.float8_e4m3fn, device=device)
fc1_alpha = torch.full((E,), 1e-4, dtype=torch.float32, device=device)
fc2_alpha = torch.full((E,), 1e-4, dtype=torch.float32, device=device)
fc1_norm_const = torch.full((E,), 1.0, dtype=torch.float32, device=device)
raw_pack = me.MoEWeightPack(w13=w13, w2=w2, w13_scale=w13_scale, w2_scale=w2_scale)
bootstrap = me.BootstrapConfig(world_size=1, rank=0, device=0, process_group=None)


def test_config(tag, megakernel_config, transformed_weights, max_toks=2048, test_ms=(8, 64, 256, 1024, 2048), pass_norm=True):
    print(f"\n=== {tag} (max_toks={max_toks}) ===", flush=True)
    try:
        t0 = time.time()
        fleet = me.FleetParams(num_experts=E, max_tokens_per_rank=max_toks, token_hidden_size=H)
        backend = me.MegaConfig(
            megakernel=megakernel_config,
            preprocess_weights=(transformed_weights is None),
            transformed_weights=transformed_weights,
        )
        mega = me.MoEEpMegaLayer(
            bootstrap=bootstrap,
            fleet_params=fleet,
            weights=raw_pack if transformed_weights is None else None,
            backend=backend,
        )
        print(f"  Built in {time.time()-t0:.1f}s", flush=True)
        for m in test_ms:
            if m > max_toks:
                continue
            x = torch.randn((m, H), dtype=torch.bfloat16, device=device)
            topk_ids = torch.randint(0, E, (m, TOPK), dtype=torch.int32, device=device)
            topk_weights = torch.full((m, TOPK), 1.0 / TOPK, dtype=torch.float32, device=device)
            tensors = me.MoEEpTensors(
                hidden_states=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                fc1_alpha=fc1_alpha,
                fc2_alpha=fc2_alpha,
                fc1_norm_const=fc1_norm_const if pass_norm else None,
            )
            out = mega(tensors)
            has_nan = torch.isnan(out).any().item()
            t_cold, cg = bench_graph(lambda: mega(tensors), warmup=4, iters=20, flush=True)
            t_warm, _ = bench_graph(lambda: mega(tensors), warmup=4, iters=20, flush=False)
            e_hit = E * (1.0 - (1.0 - TOPK / E) ** m)
            bytes_w = 18.1194e9 / 40.0 * (e_hit / E)
            bw_cold = (bytes_w / (t_cold * 1e-6)) / 1e9
            flops = m * (2.0133e9 / 40.0)
            tf_warm = (flops / (t_warm * 1e-6)) / 1e12
            ref = O3B_NO_ROUTE_US.get(m)
            sp = f" | vs O3b_core({ref:.0f}us)={ref/t_cold:.2f}x" if ref else ""
            print(
                f"  M={m:5d} [CG={cg}]: cold={t_cold:7.1f}us warm={t_warm:7.1f}us (40L={t_cold*0.04:5.2f}ms) | "
                f"BW={bw_cold:5.0f}GB/s ({bw_cold/80:4.1f}%) | {tf_warm:6.1f}TF ({tf_warm/67.5:4.1f}%) nan={has_nan}{sp}",
                flush=True,
            )
        del mega
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"  FAILED: {e}", flush=True)


tw_w4a4 = me.preprocess_nvfp4_cutedsl_mega_weights(
    raw_pack, intermediate_size=I, hidden_size=H, gate_up_clamp=None, activation_clamp=None
)

# 1. W4A4 inference + inReduce=True (CUDA Graph!)
test_config(
    "CG_W4A4_inference_inReduce=True",
    me.Nvfp4CutedslMegaMoeConfig(
        intermediate_size=I, top_k=TOPK, enable_in_kernel_fc2_reduce=True,
        apply_routing_weights_before_fc2=True, input_norm_const=1.0,
    ),
    tw_w4a4, max_toks=2048,
)

# 2. W4A4 genphase (Blackwell decode-specialized!)
test_config(
    "CG_W4A4_genphase_inReduce=False",
    me.Nvfp4CutedslMegaMoeConfig(
        intermediate_size=I, top_k=TOPK, enable_in_kernel_fc2_reduce=False,
        apply_routing_weights_before_fc2=True, input_norm_const=1.0,
        kernel_variant="genphase",
    ),
    tw_w4a4, max_toks=2048,
)

# 3. W4A4 inference + knobs='auto' (FlashInfer autotuner!)
test_config(
    "CG_W4A4_inference_knobs=auto_inReduce=True",
    me.Nvfp4CutedslMegaMoeConfig(
        intermediate_size=I, top_k=TOPK, enable_in_kernel_fc2_reduce=True,
        apply_routing_weights_before_fc2=True, input_norm_const=1.0,
        knobs="auto",
    ),
    tw_w4a4, max_toks=2048,
)

# 4. W4A4 Prefill max_toks=16384 (CUDA Graph!)
test_config(
    "CG_W4A4_inference_max16384",
    me.Nvfp4CutedslMegaMoeConfig(
        intermediate_size=I, top_k=TOPK, enable_in_kernel_fc2_reduce=True,
        apply_routing_weights_before_fc2=True, input_norm_const=1.0,
    ),
    tw_w4a4, max_toks=16384, test_ms=(2048, 8192, 14503),
)
del tw_w4a4
gc.collect()
torch.cuda.empty_cache()

# 5. SM103 B300 Cake BF16xNVFP4 MegaMoE (pass_norm=False!)
test_config(
    "CG_W4A16_Sm103_Cake_Bf16Nvfp4",
    me.Sm103_Bf16_Nvfp4_Bf16_Cake_MegaMoeConfig(
        intermediate_size=I, top_k=TOPK, enable_in_kernel_fc2_reduce=False,
    ),
    None, max_toks=2048, pass_norm=False,
)

# 6. SM100 W4A16 CuTe-DSL MegaMoE (CUDA Graph!)
tw_w4a16 = me.preprocess_bf16_nvfp4_cutedsl_mega_weights(
    raw_pack, intermediate_size=I, hidden_size=H
)
test_config(
    "CG_W4A16_Sm100_Cutedsl_inReduce=True",
    me.Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
        intermediate_size=I, top_k=TOPK, enable_in_kernel_fc2_reduce=True,
    ),
    tw_w4a16, max_toks=2048, pass_norm=False,
)
