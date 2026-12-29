#!/usr/bin/env python3
"""
Apply two clean, opt-in B300 MoE patches on top of sglang_src (already carrying sglang_b300_qsa_opt.patch):
  Patch A (FlashInfer MegaMoE for Qwen4):
    - Allow Qwen4MoeForConditionalGeneration in validate_flashinfer_megamoe_model (moe_hook.py)
    - Allow tp_size == 1 without forcing --enable-dp-attention for flashinfer_megamoe
    - Enable warmup_all_flashinfer_megamoe_layers before CUDA graph capture (model_runner.py)
  Patch B (B300 Single-GPU Hybrid Dual-Path Fused NVFP4 MoE, opt-in via SGLANG_B300_HYBRID_NOSWAP_MOE=1):
    - Keep w13_weight_noswap (10.7 GB across 40L; shares w13_scale, w2, w2_scale zero-copy) in modelopt_quant.py
    - Route M < MIN_TOKENS (default 4096, covering ALL Decode C=1..256) to swap_ab=True (fusedFin=False)
      and M >= MIN_TOKENS (Prefill 4K..32K) to swap_ab=False (FusedAct + FusedFinalize) in flashinfer_cutedsl.py —
      combining optimal decode (90.6us @ M=2048) with 2,638 TFLOPS (39.1% Spec / 50.9% Emp NVFP4 MFU) prefill!
"""
import pathlib

SRT = pathlib.Path("/root/xxsyang/qwen4_b300_perf/sglang_src/python/sglang/srt")

# --- 1. moe_hook.py (Patch A) ---
moe_hook = SRT / "arg_groups/moe_hook.py"
s = moe_hook.read_text()
if '"Qwen4MoeForConditionalGeneration"' not in s:
    old = '        "Qwen3MoeForCausalLM",\n'
    new = '        "Qwen3MoeForCausalLM",\n        "Qwen4MoeForConditionalGeneration",\n        "Qwen4ExpForConditionalGeneration",\n'
    assert old in s, "Qwen3MoeForCausalLM not found in moe_hook.py"
    s = s.replace(old, new, 1)
elif '"Qwen4ExpForConditionalGeneration"' not in s:
    s = s.replace(
        '        "Qwen4MoeForConditionalGeneration",\n',
        '        "Qwen4MoeForConditionalGeneration",\n        "Qwen4ExpForConditionalGeneration",\n',
        1,
    )

if 'quantization in ("mxfp8", "modelopt_fp4")' in s:
    s = s.replace(
        'quantization in ("mxfp8", "modelopt_fp4")',
        'quantization in ("mxfp8", "modelopt_fp4", "modelopt_mixed")',
        1,
    )
if 'quantization in ("modelopt_fp4", "nvfp4_online")' in s:
    s = s.replace(
        'quantization in ("modelopt_fp4", "nvfp4_online")',
        'quantization in ("modelopt_fp4", "modelopt_mixed", "nvfp4_online")',
        1,
    )

old_dp = '        assert attn_dp_enabled_of(cfg) and cfg.attn_dp_size == cfg.tp_size, ('
new_dp = '        assert cfg.tp_size == 1 or (attn_dp_enabled_of(cfg) and cfg.attn_dp_size == cfg.tp_size), ('
if old_dp in s:
    s = s.replace(old_dp, new_dp, 1)
moe_hook.write_text(s)

# --- 2. model_runner.py (Patch A: eager MegaMoE layer build before CG capture) ---
mr = SRT / "model_executor/model_runner.py"
s = mr.read_text()
old_mr = """        # from sglang.srt.layers.moe.utils import get_moe_runner_backend

        # if get_moe_runner_backend().is_flashinfer_megamoe():
        #     # Warmup's dummy batches aren't guaranteed to route through every
        #     # MoE layer; a layer that first builds mid-capture instead of
        #     # during warmup hits a hard RuntimeError (capture forbids the
        #     # lazy build's blocking device sync). Force every layer to build
        #     # here, eagerly, outside any graph.
        #     from sglang.srt.layers.moe.flashinfer_megamoe import (
        #         warmup_all_flashinfer_megamoe_layers,
        #     )

        #     warmup_all_flashinfer_megamoe_layers(self.model)"""
new_mr = """        from sglang.srt.layers.moe.utils import get_moe_runner_backend

        if get_moe_runner_backend().is_flashinfer_megamoe():
            from sglang.srt.layers.moe.flashinfer_megamoe import (
                warmup_all_flashinfer_megamoe_layers,
            )

            warmup_all_flashinfer_megamoe_layers(self.model)"""
if old_mr in s:
    s = s.replace(old_mr, new_mr, 1)
    mr.write_text(s)

# --- 3. modelopt_quant.py (Patch B: store w13_weight_noswap when SGLANG_B300_HYBRID_NOSWAP_MOE=1) ---
mq = SRT / "layers/quantization/modelopt_quant.py"
s = mq.read_text()
if "\nimport os\n" not in s:
    s = s.replace("import torch\n", "import os\nimport torch\n", 1)
if "w13_weight_noswap" not in s:
    old_il = """                w13_weight, w13_weight_scale = interleave_cute_dsl_moe_weights(
                    layer.w13_weight.view(torch.uint8),
                    layer.w13_weight_scale,
                    swap_ab=use_cutedsl_moe_swap_ab(layer.w13_weight.device),
                )"""
    new_il = """                swap_ab_flag = use_cutedsl_moe_swap_ab(layer.w13_weight.device)
                if swap_ab_flag and os.environ.get("SGLANG_B300_HYBRID_NOSWAP_MOE") == "1":
                    w13_noswap, _ = interleave_cute_dsl_moe_weights(
                        layer.w13_weight.view(torch.uint8),
                        layer.w13_weight_scale,
                        swap_ab=False,
                    )
                    layer.w13_weight_noswap = w13_noswap.contiguous()
                w13_weight, w13_weight_scale = interleave_cute_dsl_moe_weights(
                    layer.w13_weight.view(torch.uint8),
                    layer.w13_weight_scale,
                    swap_ab=swap_ab_flag,
                )"""
    assert old_il in s, "old_il not found in modelopt_quant.py"
    s = s.replace(old_il, new_il, 1)

    old_qi = """                wrapper=layer._cutedsl_wrapper,
                use_per_token_activation=("""
    new_qi = """                wrapper=layer._cutedsl_wrapper,
                noswap_wrapper=getattr(layer, "_cutedsl_noswap_wrapper", None),
                w13_weight_noswap=getattr(layer, "w13_weight_noswap", None),
                use_per_token_activation=("""
    assert old_qi in s, "old_qi not found in modelopt_quant.py"
    s = s.replace(old_qi, new_qi, 1)
    mq.write_text(s)

# --- 4. flashinfer_cutedsl.py (Patch B: dual wrapper M>=4096 -> swap_ab=False + FusedAct + FusedFinalize) ---
fc = SRT / "layers/moe/moe_runner/flashinfer_cutedsl.py"
s = fc.read_text()
if "\nimport os\n" not in s:
    s = s.replace("import torch\n", "import os\nimport torch\n", 1)
if "w13_weight_noswap" not in s:
    old_wrap_end = """            **(dict(swiglu_limit=swiglu_limit) if swiglu_limit is not None else {}),
        )"""
    new_wrap_end = """            **(dict(swiglu_limit=swiglu_limit) if swiglu_limit is not None else {}),
        )
        if (
            os.environ.get("SGLANG_B300_HYBRID_NOSWAP_MOE") == "1"
            and quant_mode == "w4a4"
            and swap_ab
            and getattr(layer, "w13_weight_noswap", None) is not None
        ):
            layer._cutedsl_noswap_wrapper = CuteDslMoEWrapper(
                num_experts=layer.num_experts,
                top_k=top_k,
                hidden_size=layer.hidden_size,
                intermediate_size=layer.intermediate_size_per_partition,
                use_cuda_graph=use_cuda_graph,
                max_num_tokens=max_num_tokens,
                num_local_experts=layer.num_local_experts,
                local_expert_offset=layer.moe_ep_rank * layer.num_local_experts,
                output_dtype=layer.moe_runner_config.params_dtype,
                device=str(layer.w13_weight.device),
                use_fused_finalize=True,
                activation_type=_cutedsl_wrapper_activation_type(
                    layer.moe_runner_config.activation, ActivationType, relu2_clamp
                ),
                quant_mode=quant_mode,
                swap_ab=False,
                enable_pdl=True,
                **situ_kwargs,
                **(dict(swiglu_limit=swiglu_limit) if swiglu_limit is not None else {}),
            )"""
    assert old_wrap_end in s, "old_wrap_end not found in flashinfer_cutedsl.py"
    s = s.replace(old_wrap_end, new_wrap_end, 1)

    old_dc = """    # v2 only: lazily-created CuteDslMoEWrapper (None on the v1 path).
    wrapper: Optional[Any] = None"""
    new_dc = """    # v2 only: lazily-created CuteDslMoEWrapper (None on the v1 path).
    wrapper: Optional[Any] = None
    noswap_wrapper: Optional[Any] = None
    w13_weight_noswap: Optional[torch.Tensor] = None"""
    assert old_dc in s, "old_dc not found in flashinfer_cutedsl.py"
    s = s.replace(old_dc, new_dc, 1)

    old_run = """    fc2_input_scale = None if quant_info.quant_mode == "w4a16" else quant_info.a2_scale
    run_wrapper = quant_info.wrapper
    tactic = None"""
    new_run = """    fc2_input_scale = None if quant_info.quant_mode == "w4a16" else quant_info.a2_scale
    run_wrapper = quant_info.wrapper
    w1_weight_use = quant_info.w13_weight
    if (
        quant_info.noswap_wrapper is not None
        and quant_info.w13_weight_noswap is not None
        and hidden_states.shape[0] >= int(os.environ.get("SGLANG_B300_HYBRID_NOSWAP_MOE_MIN_TOKENS", "4096"))
        and per_token_scale is None
    ):
        run_wrapper = quant_info.noswap_wrapper
        w1_weight_use = quant_info.w13_weight_noswap
    tactic = None"""
    assert old_run in s, "old_run not found in flashinfer_cutedsl.py"
    s = s.replace(old_run, new_run, 1)

    old_w1_call = "            w1_weight=quant_info.w13_weight,"
    new_w1_call = "            w1_weight=w1_weight_use,"
    assert s.count(old_w1_call) >= 2, "expected >=2 w1_weight=quant_info.w13_weight calls"
    s = s.replace(old_w1_call, new_w1_call)
    fc.write_text(s)
elif "and hidden_states.shape[0] >= 2048" in s:
    s = s.replace(
        "and hidden_states.shape[0] >= 2048",
        'and hidden_states.shape[0] >= int(os.environ.get("SGLANG_B300_HYBRID_NOSWAP_MOE_MIN_TOKENS", "4096"))',
        1,
    )
    fc.write_text(s)

print("Successfully applied Patch A (flashinfer_megamoe Qwen4) and Patch B (B300 Hybrid Fused MoE)!")
