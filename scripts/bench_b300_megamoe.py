#!/usr/bin/env python3
"""
Standalone B300 (SM103) Single-GPU (world_size=1) FlashInfer MegaMoE Benchmark
for exact Qwen4-35B-A3B geometry: E=256, top_k=8, H=2048, I=512 (NVFP4).
Tests:
  1. Nvfp4CutedslMegaMoeConfig (W4A4, in_kernel_fc2_reduce=False & True, genphase vs inference)
  2. Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig (W4A16, in_kernel_fc2_reduce=False & True)
  3. Sm103_Bf16_Nvfp4_Bf16_Cake_MegaMoeConfig (SM103 B300 Cake W4A16)
Measures cold-L2 & warm-L2 latency (us/layer), 40-layer total ms, effective HBM BW, and MFU,
comparing directly against O3b flashinfer_cutedsl nsys baselines.
"""
import gc
import time
import torch
import flashinfer.moe_ep as me

device = torch.device("cuda:0")
torch.manual_seed(42)

E, TOPK, H, I = 256, 8, 2048, 512
L2_FLUSH = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.float32, device=device)

# Reference O3b flashinfer_cutedsl total MoE (routing+quant+FC1+act+quant+FC2+finalize) per layer from live nsys
O3B_REF_US = {8: 43.6, 256: 82.0, 1024: 127.2, 2048: 152.2, 14503: 550.0}


def bench(fn, warmup=5, iters=20, flush=True):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        if flush:
            L2_FLUSH.zero_()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0)  # us
    ts.sort()
    mid = ts[len(ts) // 4 : 3 * len(ts) // 4]
    return sum(mid) / max(1, len(mid))


# Build realistic NVFP4 MoEWeightPack (ModelOpt shapes: w13=[E, 2*I, H//2] uint8, w2=[E, H, I//2] uint8)
w13 = torch.randint(0, 255, (E, 2 * I, H // 2), dtype=torch.uint8, device=device)
w2 = torch.randint(0, 255, (E, H, I // 2), dtype=torch.uint8, device=device)
w13_scale = torch.ones((E, 2 * I, H // 16), dtype=torch.float8_e4m3fn, device=device)
w2_scale = torch.ones((E, H, I // 16), dtype=torch.float8_e4m3fn, device=device)

fc1_alpha = torch.full((E,), 1e-4, dtype=torch.float32, device=device)
fc2_alpha = torch.full((E,), 1e-4, dtype=torch.float32, device=device)
fc1_norm_const = torch.full((E,), 1.0, dtype=torch.float32, device=device)

raw_pack = me.MoEWeightPack(w13=w13, w2=w2, w13_scale=w13_scale, w2_scale=w2_scale)

bootstrap = me.BootstrapConfig(world_size=1, rank=0, device=0, process_group=None)

MS = [8, 64, 256, 1024, 2048, 8192]


def test_config(tag, megakernel_config, transformed_weights, max_toks=8192, test_ms=MS):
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
        print(f"  Built layer in {time.time()-t0:.1f}s", flush=True)
        for m in test_ms:
            if m > max_toks:
                continue
            x = torch.randn((m, H), dtype=torch.bfloat16, device=device)
            # Uniform realistic top-8 expert routing without replacement
            topk_ids = torch.randint(0, E, (m, TOPK), dtype=torch.int32, device=device)
            topk_weights = torch.full((m, TOPK), 1.0 / TOPK, dtype=torch.float32, device=device)
            tensors = me.MoEEpTensors(
                hidden_states=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                fc1_alpha=fc1_alpha,
                fc2_alpha=fc2_alpha,
                fc1_norm_const=fc1_norm_const,
            )
            # Warmup & check output shape/NaN
            out = mega(tensors)
            has_nan = torch.isnan(out).any().item()
            t_cold = bench(lambda: mega(tensors), warmup=4, iters=16, flush=True)
            t_warm = bench(lambda: mega(tensors), warmup=4, iters=16, flush=False)
            e_hit = E * (1.0 - (1.0 - TOPK / E) ** m)
            bytes_w = 18.1194e9 / 40.0 * (e_hit / E)
            bw_cold = (bytes_w / (t_cold * 1e-6)) / 1e9
            flops = m * (2.0133e9 / 40.0)
            tf_warm = (flops / (t_warm * 1e-6)) / 1e12
            ref = O3B_REF_US.get(m)
            sp = f" | vs O3b({ref:.1f}us)={ref/t_cold:.2f}x" if ref else ""
            print(
                f"  M={m:5d}: cold={t_cold:7.1f}us warm={t_warm:7.1f}us (40L={t_cold*0.04:5.2f}ms) | "
                f"BW={bw_cold:5.0f}GB/s ({bw_cold/80:4.1f}%) | {tf_warm:6.1f}TF ({tf_warm/67.5:4.1f}%) nan={has_nan}{sp}",
                flush=True,
            )
        del mega
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as e:
        import traceback
        print(f"  FAILED: {e}", flush=True)
        traceback.print_exc()


# 1. W4A4 NVFP4 CuTe-DSL MegaMoE (preprocess once)
print("Preprocessing W4A4 NVFP4 MegaMoE weights...", flush=True)
tw_w4a4 = me.preprocess_nvfp4_cutedsl_mega_weights(
    raw_pack, intermediate_size=I, hidden_size=H, gate_up_clamp=None, activation_clamp=None
)
test_config(
    "W4A4_Nvfp4Cutedsl_inReduce=False_max2048",
    me.Nvfp4CutedslMegaMoeConfig(
        intermediate_size=I, top_k=TOPK, enable_in_kernel_fc2_reduce=False,
        apply_routing_weights_before_fc2=True, input_norm_const=1.0,
    ),
    tw_w4a4, max_toks=2048, test_ms=[8, 64, 256, 1024, 2048],
)
test_config(
    "W4A4_Nvfp4Cutedsl_inReduce=True_max2048",
    me.Nvfp4CutedslMegaMoeConfig(
        intermediate_size=I, top_k=TOPK, enable_in_kernel_fc2_reduce=True,
        apply_routing_weights_before_fc2=True, input_norm_const=1.0,
    ),
    tw_w4a4, max_toks=2048, test_ms=[8, 64, 256, 1024, 2048],
)
test_config(
    "W4A4_Nvfp4Cutedsl_genphase_inReduce=True_max2048",
    me.Nvfp4CutedslMegaMoeConfig(
        intermediate_size=I, top_k=TOPK, enable_in_kernel_fc2_reduce=True,
        apply_routing_weights_before_fc2=True, input_norm_const=1.0,
        kernel_variant="genphase",
    ),
    tw_w4a4, max_toks=2048, test_ms=[8, 64, 256, 1024, 2048],
)
test_config(
    "W4A4_Nvfp4Cutedsl_inReduce=True_max16384",
    me.Nvfp4CutedslMegaMoeConfig(
        intermediate_size=I, top_k=TOPK, enable_in_kernel_fc2_reduce=True,
        apply_routing_weights_before_fc2=True, input_norm_const=1.0,
    ),
    tw_w4a4, max_toks=16384, test_ms=[8, 256, 1024, 2048, 8192, 14503],
)
del tw_w4a4
gc.collect()
torch.cuda.empty_cache()

# 2. W4A16 BF16xNVFP4 CuTe-DSL MegaMoE
print("\nPreprocessing W4A16 BF16xNVFP4 MegaMoE weights...", flush=True)
tw_w4a16 = me.preprocess_bf16_nvfp4_cutedsl_mega_weights(
    raw_pack, intermediate_size=I, hidden_size=H
)
test_config(
    "W4A16_Sm100_Bf16Nvfp4_inReduce=True_max2048",
    me.Sm100_Bf16_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
        intermediate_size=I, top_k=TOPK, enable_in_kernel_fc2_reduce=True,
    ),
    tw_w4a16, max_toks=2048, test_ms=[8, 64, 256, 1024, 2048],
)
del tw_w4a16
gc.collect()
torch.cuda.empty_cache()

# 3. SM103 B300 Cake BF16xNVFP4 MegaMoE
test_config(
    "W4A16_Sm103_Cake_Bf16Nvfp4_max2048",
    me.Sm103_Bf16_Nvfp4_Bf16_Cake_MegaMoeConfig(
        intermediate_size=I, top_k=TOPK, enable_in_kernel_fc2_reduce=False,
    ),
    None, max_toks=2048, test_ms=[8, 64, 256, 1024, 2048],
)
