"""Map kernel names (by position in a target layer) to SGLang call sites in snap-K/python/sglang."""

M = "srt/models/muse_spark.py"


def gemm_like(n):
    return "nvjet" in n or "gemm" in n.lower() or "Kernel2" in n or "cutlass_80" in n


def target_layer_roles(rows):
    """rows: positional rows of one target layer (dicts with name, stream). Returns a list of role strings."""
    main = max(set(r["stream"] for r in rows), key=lambda s: sum(r["stream"] == s for r in rows))
    roles = []
    main_gemms = 0
    side_gemms = 0
    boundaries = 0
    attn_seen = False
    for i, r in enumerate(rows):
        n = r["full"] if "full" in r else r["name"]
        side = r["stream"] != main
        role = "?"
        if "splitKreduce" in n:
            role = "cuBLAS split-K reduce of the GEMM before it" + (" (side stream)" if side else "")
        elif side and gemm_like(n):
            side_gemms += 1
            if "nvjet" in n:
                role = (f"router logits, split-bf16 {'hi' if side_gemms == 1 else 'lo'} GEMM [32 x 8192] -> fp32 "
                        f"(MuseSpark1xRouter.forward_split2, {M}:{266 if side_gemms == 1 else 267}), side stream")
            else:
                role = (f"router logits GEMM, fp32 [32 x 8192], TF32 cuBLAS split-K 52 "
                        f"(MuseSpark1xRouter.forward -> F.linear, {M}:274), side stream")
        elif side and "elementwise" in n:
            role = f"router split2 accumulate acc += lo (MuseSpark1xRouter.forward_split2, {M}:267), side stream"
        elif "routing_kernel" in n:
            role = ("fused routing: sigmoid + biased top-8 + renorm + scale (FusedMuseSparkRouting, "
                    "kernels/ops/moe/muse_spark_routing.py, jit csrc/muse_spark/routing.cuh; " + M + ":1031)"
                    + (", side stream" if side else ""))
        elif "router_gemm" in n or "RouterGemv" in n:
            role = "router GEMV (kernels/ops/gemm/muse_spark_router_gemm*)" + (", side stream" if side else "")
        elif "attn8w_kernel" in n or "attn8_kernel" in n or "lean8s_kernel" in n:
            attn_seen = True
            variant = "lean8s" if "lean8s" in n else ("attn8w" if "attn8w" in n else "attn8")
            role = (f"fused verify attention: QK-norm + RoPE + FP8 KV store + attention + o-norm*sigmoid(gate) "
                    f"({variant}; kernels/ops/attention/muse_spark_verify_attention.py, {M}:548)")
        elif "norm_residual" in n:
            boundaries += 1
            if boundaries == 1:
                role = (f"attn boundary: post-attn norm + gated residual + pre-FFN norm (+ fp32 router input at <= 8 tokens) "
                        f"(FusedPostNormResidualPreNorm, kernels/ops/layernorm/muse_spark_norm_residual.py; {M}:1273)")
            else:
                role = (f"FFN boundary: post-FFN norm + gated residual + next layer's input norm "
                        f"(FusedPostNormResidualPreNorm; {M}:1296)")
        elif "moe_kernel" in n:
            role = ("routed NVFP4 experts, one persistent kernel: gate/up GEMM + SiLU + down GEMM + post-expert norm "
                    "+ top-k weighted sum (muse_spark_nvfp4_experts, kernels/ops/moe/muse_spark_nvfp4_experts.py; "
                    "srt/layers/muse_spark/muse_spark_fp4_moe.py:608)")
        elif "layer_norm_kernel" in n:
            role = ("pre-expert RMSNorm, torch F.rms_norm (MuseSpark1xRMSNorm.forward, "
                    "srt/layers/muse_spark/muse_spark_layers.py:117, called from muse_spark_fp4_moe.py:604)")
        elif gemm_like(n):
            main_gemms += 1
            if main_gemms == 1:
                role = f"QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelLinear; {M}:545)"
            elif main_gemms == 2:
                role = f"o_proj, bf16 [8192 x 1024] (RowParallelLinear; {M}:551)"
            elif main_gemms == 3:
                role = f"pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispatch -> F.linear; {M}:1014)"
            elif main_gemms == 4:
                role = f"unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dispatch -> F.linear; {M}:932)"
            else:
                role = "GEMM (unplaced)"
        elif "elementwise" in n and i == 0:
            role = (f"fp32 -> bf16 copy of the residual stream for the DFlash aux hidden state "
                    f"(stream.to(operator_dtype), {M}:1489; only the 5 captured layers of 62 in the real model)")
        elif "memset" in n:
            role = "memset (graph node)"
        else:
            role = "?"
        roles.append(role)
    return roles
