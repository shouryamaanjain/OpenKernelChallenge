
### c1.json: 125 steady steps, median step period 8080.9 us, verify tokens 8

| part | launches | kernel us | positive gaps us | GPU idle us |
|---|---|---|---|---|
| draft graph | 132 | 4632.8 | 78.8 | 78.8 |
| eager between draft and target | 9 | 13.5 | 24.9 | 24.9 |
| target prologue | 9 | 31.1 | 20.3 | 18.8 |
| target layer 0 | 15 | 347.6 | 8.9 | 5.3 |
| target layer 1 | 15 | 375.2 | 8.4 | 4.6 |
| target layer 2 | 15 | 373.1 | 8.3 | 4.7 |
| target layer 3 | 15 | 354.1 | 8.2 | 4.6 |
| target layer 4 | 14 | 323.3 | 8.4 | 5.2 |
| target epilogue (in graph) | 14 | 1206.6 | 11.5 | 11.5 |
| eager overlapping target | 4 | 7.0 | 2.7 | 0.0 |
| eager tail after target | 37 | 370.3 | 57.8 | 54.1 |
| whole step (draft start -> last op) | 279 | 8043.1 | 239.8 | 212.8 |

#### c1.json target layer 0 (sliding)

| # | kernel (demangled, shortened) | stream | grid | med us | p10-p90 | gap | same-stream gap | role / call site |
|---|---|---|---|---|---|---|---|---|
| 0 | `at::native::vectorized_elementwise_kernel` | 13 | 64x1x1 | 1.2 | 1.2-1.3 | 0.4 | 0.4 | fp32 -> bf16 copy of the residual stream for the DFlash aux hidden state (stream.to(operator_dtype), srt/models/muse_spark.py:1489; only the 5 captured layers of 62 in the real model) |
| 1 | `nvjet_sm90_tst_64x8_64x16_4x1_v_bz_splitK_TNT` | 13 | 4x18x1 | 16.4 | 16.2-16.6 | 0.5 | 0.5 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelLinear; srt/models/muse_spark.py:545) |
| 2 | `cublasLt::splitKreduce_kernel` | 13 | 72x1x1 | 1.9 | 1.8-1.9 | 0.6 | 0.6 | cuBLAS split-K reduce of the GEMM before it |
| 3 | `sglang::anon::lean8s_kernel` | 13 | 16x4x1 | 5.9 | 5.8-6.1 | 0.5 | 0.5 | fused verify attention: QK-norm + RoPE + FP8 KV store + attention + o-norm*sigmoid(gate) (lean8s; kernels/ops/attention/muse_spark_verify_attention.py, srt/models/muse_spark.py:548) |
| 4 | `nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 8.4 | 8.3-8.6 | 0.4 | 0.4 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/muse_spark.py:551) |
| 5 | `sglang::muse_spark_norm_residual_kernel` | 13 | 8x1x1 | 5.2 | 5.1-5.4 | 0.2 | 0.2 | attn boundary: post-attn norm + gated residual + pre-FFN norm (+ fp32 router input at <= 8 tokens) (FusedPostNormResidualPreNorm, kernels/ops/layernorm/muse_spark_norm_residual.py; srt/models/muse_spark.py:1273) |
| 6 | `nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT` | 13 | 2x64x1 | 26.8 | 26.6-27.5 | 0.4 | 0.4 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:1014) |
| 7 | `cutlass::Kernel2` | 560 | 1x1x52 | 32.2 | 31.8-32.9 | -26.5 | -26.5 | router logits GEMM, fp32 [32 x 8192], TF32 cuBLAS split-K 52 (MuseSpark1xRouter.forward -> F.linear, srt/models/muse_spark.py:274), side stream |
| 8 | `cublasLt::splitKreduce_kernel` | 13 | 128x1x1 | 2.0 | 1.9-2.1 | -5.6 | 0.0 | cuBLAS split-K reduce of the GEMM before it |
| 9 | `cublasLt::splitKreduce_kernel` | 560 | 1x1x1 | 3.6 | 3.5-3.7 | 3.9 | 0.3 | cuBLAS split-K reduce of the GEMM before it (side stream) |
| 10 | `sglang::muse_spark::routing_kernel` | 560 | 8x1x1 | 4.1 | 4.0-4.2 | -1.9 | -1.9 | fused routing: sigmoid + biased top-8 + renorm + scale (FusedMuseSparkRouting, kernels/ops/moe/muse_spark_routing.py, jit csrc/muse_spark/routing.cuh; srt/models/muse_spark.py:1031), side stream |
| 11 | `at::native::anon::vectorized_layer_norm_kernel` | 13 | 8x1x1 | 6.3 | 6.1-6.5 | 0.4 | 10.0 | pre-expert RMSNorm, torch F.rms_norm (MuseSpark1xRMSNorm.forward, srt/layers/muse_spark/muse_spark_layers.py:117, called from muse_spark_fp4_moe.py:604) |
| 12 | `sglang::anon::moe_kernel` | 13 | 132x1x1 | 202.3 | 185.0-223.0 | 0.4 | 0.4 | routed NVFP4 experts, one persistent kernel: gate/up GEMM + SiLU + down GEMM + post-expert norm + top-k weighted sum (muse_spark_nvfp4_experts, kernels/ops/moe/muse_spark_nvfp4_experts.py; srt/layers/muse_spark/muse_spark_fp4_moe.py:608) |
| 13 | `nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 26.3 | 26.1-27.3 | 0.8 | 0.8 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:932) |
| 14 | `sglang::muse_spark_norm_residual_kernel` | 13 | 8x1x1 | 4.2 | 4.1-4.4 | 0.0 | 0.0 | FFN boundary: post-FFN norm + gated residual + next layer's input norm (FusedPostNormResidualPreNorm; srt/models/muse_spark.py:1296) |

Sum of median durations 346.6 us; sum of positive gaps 8.6 us; median wall incl. leading gap 322.1 us; 15 launches; 125/125 instances share this sequence.

Memory floor at 3.0 TB/s:

| # | op | bytes MB | floor us | measured us | measured / floor |
|---|---|---|---|---|---|
| 1 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelL | 37.7 | 12.6 | 16.4 | 1.30x |
| 4 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/mu | 16.8 | 5.6 | 8.4 | 1.50x |
| 6 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispat | 67.1 | 22.4 | 26.8 | 1.20x |
| 7 | router logits GEMM, fp32 [32 x 8192], TF32 cuBLAS split-K 52 | 1.0 | 0.3 | 32.2 | 92.01x |
| 12 | routed NVFP4 experts, one persistent kernel (~28.8 distinct  | 815.3 | 271.8 | 202.3 | 0.74x |
| 13 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dis | 67.1 | 22.4 | 26.3 | 1.18x |

#### c1.json target layer 1 (full attention)

| # | kernel (demangled, shortened) | stream | grid | med us | p10-p90 | gap | same-stream gap | role / call site |
|---|---|---|---|---|---|---|---|---|
| 0 | `at::native::vectorized_elementwise_kernel` | 13 | 64x1x1 | 1.3 | 1.3-1.4 | 0.4 | 0.4 | fp32 -> bf16 copy of the residual stream for the DFlash aux hidden state (stream.to(operator_dtype), srt/models/muse_spark.py:1489; only the 5 captured layers of 62 in the real model) |
| 1 | `nvjet_sm90_tst_64x8_64x16_4x1_v_bz_splitK_TNT` | 13 | 4x18x1 | 15.9 | 15.7-16.7 | 0.4 | 0.4 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelLinear; srt/models/muse_spark.py:545) |
| 2 | `cublasLt::splitKreduce_kernel` | 13 | 72x1x1 | 2.0 | 2.0-2.0 | 0.1 | 0.1 | cuBLAS split-K reduce of the GEMM before it |
| 3 | `sglang::anon::attn8_kernel` | 13 | 8x15x1 | 15.2 | 14.9-15.8 | 0.5 | 0.5 | fused verify attention: QK-norm + RoPE + FP8 KV store + attention + o-norm*sigmoid(gate) (attn8; kernels/ops/attention/muse_spark_verify_attention.py, srt/models/muse_spark.py:548) |
| 4 | `nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 8.4 | 8.3-8.6 | 0.4 | 0.4 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/muse_spark.py:551) |
| 5 | `sglang::muse_spark_norm_residual_kernel` | 13 | 8x1x1 | 5.2 | 5.1-5.3 | 0.2 | 0.2 | attn boundary: post-attn norm + gated residual + pre-FFN norm (+ fp32 router input at <= 8 tokens) (FusedPostNormResidualPreNorm, kernels/ops/layernorm/muse_spark_norm_residual.py; srt/models/muse_spark.py:1273) |
| 6 | `nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT` | 13 | 2x64x1 | 26.8 | 26.6-27.6 | 0.4 | 0.4 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:1014) |
| 7 | `cutlass::Kernel2` | 560 | 1x1x52 | 32.5 | 31.0-33.2 | -26.5 | 291.9 | router logits GEMM, fp32 [32 x 8192], TF32 cuBLAS split-K 52 (MuseSpark1xRouter.forward -> F.linear, srt/models/muse_spark.py:274), side stream |
| 8 | `cublasLt::splitKreduce_kernel` | 13 | 128x1x1 | 2.0 | 2.0-2.2 | -5.9 | 0.0 | cuBLAS split-K reduce of the GEMM before it |
| 9 | `cublasLt::splitKreduce_kernel` | 560 | 1x1x1 | 3.7 | 3.6-3.8 | 4.0 | 0.3 | cuBLAS split-K reduce of the GEMM before it (side stream) |
| 10 | `sglang::muse_spark::routing_kernel` | 560 | 8x1x1 | 4.1 | 4.0-4.2 | -2.1 | -2.1 | fused routing: sigmoid + biased top-8 + renorm + scale (FusedMuseSparkRouting, kernels/ops/moe/muse_spark_routing.py, jit csrc/muse_spark/routing.cuh; srt/models/muse_spark.py:1031), side stream |
| 11 | `at::native::anon::vectorized_layer_norm_kernel` | 13 | 8x1x1 | 6.2 | 6.1-6.5 | 0.4 | 10.2 | pre-expert RMSNorm, torch F.rms_norm (MuseSpark1xRMSNorm.forward, srt/layers/muse_spark/muse_spark_layers.py:117, called from muse_spark_fp4_moe.py:604) |
| 12 | `sglang::anon::moe_kernel` | 13 | 132x1x1 | 220.7 | 201.8-247.6 | 0.4 | 0.4 | routed NVFP4 experts, one persistent kernel: gate/up GEMM + SiLU + down GEMM + post-expert norm + top-k weighted sum (muse_spark_nvfp4_experts, kernels/ops/moe/muse_spark_nvfp4_experts.py; srt/layers/muse_spark/muse_spark_fp4_moe.py:608) |
| 13 | `nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 25.9 | 25.7-26.8 | 0.8 | 0.8 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:932) |
| 14 | `sglang::muse_spark_norm_residual_kernel` | 13 | 8x1x1 | 4.2 | 4.1-4.4 | 0.1 | 0.1 | FFN boundary: post-FFN norm + gated residual + next layer's input norm (FusedPostNormResidualPreNorm; srt/models/muse_spark.py:1296) |

Sum of median durations 374.2 us; sum of positive gaps 8.2 us; median wall incl. leading gap 349.2 us; 15 launches; 125/125 instances share this sequence.

Memory floor at 3.0 TB/s:

| # | op | bytes MB | floor us | measured us | measured / floor |
|---|---|---|---|---|---|
| 1 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelL | 37.7 | 12.6 | 15.9 | 1.26x |
| 4 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/mu | 16.8 | 5.6 | 8.4 | 1.49x |
| 6 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispat | 67.1 | 22.4 | 26.8 | 1.20x |
| 7 | router logits GEMM, fp32 [32 x 8192], TF32 cuBLAS split-K 52 | 1.0 | 0.3 | 32.5 | 92.92x |
| 12 | routed NVFP4 experts, one persistent kernel (~28.8 distinct  | 815.3 | 271.8 | 220.7 | 0.81x |
| 13 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dis | 67.1 | 22.4 | 25.9 | 1.16x |

#### c1.json target layer 2 (sliding)

| # | kernel (demangled, shortened) | stream | grid | med us | p10-p90 | gap | same-stream gap | role / call site |
|---|---|---|---|---|---|---|---|---|
| 0 | `at::native::vectorized_elementwise_kernel` | 13 | 64x1x1 | 1.3 | 1.3-1.4 | 0.4 | 0.4 | fp32 -> bf16 copy of the residual stream for the DFlash aux hidden state (stream.to(operator_dtype), srt/models/muse_spark.py:1489; only the 5 captured layers of 62 in the real model) |
| 1 | `nvjet_sm90_tst_64x8_64x16_4x1_v_bz_splitK_TNT` | 13 | 4x18x1 | 15.9 | 15.7-16.6 | 0.5 | 0.5 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelLinear; srt/models/muse_spark.py:545) |
| 2 | `cublasLt::splitKreduce_kernel` | 13 | 72x1x1 | 2.0 | 2.0-2.0 | 0.0 | 0.0 | cuBLAS split-K reduce of the GEMM before it |
| 3 | `sglang::anon::lean8s_kernel` | 13 | 16x4x1 | 6.1 | 6.0-6.3 | 0.5 | 0.5 | fused verify attention: QK-norm + RoPE + FP8 KV store + attention + o-norm*sigmoid(gate) (lean8s; kernels/ops/attention/muse_spark_verify_attention.py, srt/models/muse_spark.py:548) |
| 4 | `nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 8.3 | 8.2-8.5 | 0.4 | 0.4 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/muse_spark.py:551) |
| 5 | `sglang::muse_spark_norm_residual_kernel` | 13 | 8x1x1 | 5.2 | 5.1-5.4 | 0.2 | 0.2 | attn boundary: post-attn norm + gated residual + pre-FFN norm (+ fp32 router input at <= 8 tokens) (FusedPostNormResidualPreNorm, kernels/ops/layernorm/muse_spark_norm_residual.py; srt/models/muse_spark.py:1273) |
| 6 | `nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT` | 13 | 2x64x1 | 26.6 | 26.4-27.3 | 0.5 | 0.5 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:1014) |
| 7 | `cutlass::Kernel2` | 560 | 1x1x52 | 32.0 | 31.2-32.8 | -26.4 | 301.1 | router logits GEMM, fp32 [32 x 8192], TF32 cuBLAS split-K 52 (MuseSpark1xRouter.forward -> F.linear, srt/models/muse_spark.py:274), side stream |
| 8 | `cublasLt::splitKreduce_kernel` | 13 | 128x1x1 | 2.0 | 2.0-2.2 | -5.6 | 0.0 | cuBLAS split-K reduce of the GEMM before it |
| 9 | `cublasLt::splitKreduce_kernel` | 560 | 1x1x1 | 4.1 | 4.0-4.2 | 3.8 | 0.3 | cuBLAS split-K reduce of the GEMM before it (side stream) |
| 10 | `sglang::muse_spark::routing_kernel` | 560 | 8x1x1 | 4.2 | 4.1-4.3 | -2.1 | -2.1 | fused routing: sigmoid + biased top-8 + renorm + scale (FusedMuseSparkRouting, kernels/ops/moe/muse_spark_routing.py, jit csrc/muse_spark/routing.cuh; srt/models/muse_spark.py:1031), side stream |
| 11 | `at::native::anon::vectorized_layer_norm_kernel` | 13 | 8x1x1 | 6.2 | 6.0-6.4 | 0.4 | 10.4 | pre-expert RMSNorm, torch F.rms_norm (MuseSpark1xRMSNorm.forward, srt/layers/muse_spark/muse_spark_layers.py:117, called from muse_spark_fp4_moe.py:604) |
| 12 | `sglang::anon::moe_kernel` | 13 | 132x1x1 | 228.1 | 203.7-248.3 | 0.4 | 0.4 | routed NVFP4 experts, one persistent kernel: gate/up GEMM + SiLU + down GEMM + post-expert norm + top-k weighted sum (muse_spark_nvfp4_experts, kernels/ops/moe/muse_spark_nvfp4_experts.py; srt/layers/muse_spark/muse_spark_fp4_moe.py:608) |
| 13 | `nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 26.0 | 25.8-27.1 | 0.8 | 0.8 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:932) |
| 14 | `sglang::muse_spark_norm_residual_kernel` | 13 | 8x1x1 | 4.2 | 4.1-4.4 | 0.0 | 0.0 | FFN boundary: post-FFN norm + gated residual + next layer's input norm (FusedPostNormResidualPreNorm; srt/models/muse_spark.py:1296) |

Sum of median durations 372.3 us; sum of positive gaps 8.0 us; median wall incl. leading gap 347.2 us; 15 launches; 125/125 instances share this sequence.

Memory floor at 3.0 TB/s:

| # | op | bytes MB | floor us | measured us | measured / floor |
|---|---|---|---|---|---|
| 1 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelL | 37.7 | 12.6 | 15.9 | 1.26x |
| 4 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/mu | 16.8 | 5.6 | 8.3 | 1.48x |
| 6 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispat | 67.1 | 22.4 | 26.6 | 1.19x |
| 7 | router logits GEMM, fp32 [32 x 8192], TF32 cuBLAS split-K 52 | 1.0 | 0.3 | 32.0 | 91.55x |
| 12 | routed NVFP4 experts, one persistent kernel (~28.8 distinct  | 815.3 | 271.8 | 228.1 | 0.84x |
| 13 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dis | 67.1 | 22.4 | 26.0 | 1.16x |

#### c1.json target layer 3 (sliding)

| # | kernel (demangled, shortened) | stream | grid | med us | p10-p90 | gap | same-stream gap | role / call site |
|---|---|---|---|---|---|---|---|---|
| 0 | `at::native::vectorized_elementwise_kernel` | 13 | 64x1x1 | 1.3 | 1.2-1.3 | 0.4 | 0.4 | fp32 -> bf16 copy of the residual stream for the DFlash aux hidden state (stream.to(operator_dtype), srt/models/muse_spark.py:1489; only the 5 captured layers of 62 in the real model) |
| 1 | `nvjet_sm90_tst_64x8_64x16_4x1_v_bz_splitK_TNT` | 13 | 4x18x1 | 16.1 | 15.8-16.7 | 0.4 | 0.4 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelLinear; srt/models/muse_spark.py:545) |
| 2 | `cublasLt::splitKreduce_kernel` | 13 | 72x1x1 | 1.9 | 1.9-2.0 | 0.0 | 0.0 | cuBLAS split-K reduce of the GEMM before it |
| 3 | `sglang::anon::lean8s_kernel` | 13 | 16x4x1 | 6.1 | 6.0-6.3 | 0.5 | 0.5 | fused verify attention: QK-norm + RoPE + FP8 KV store + attention + o-norm*sigmoid(gate) (lean8s; kernels/ops/attention/muse_spark_verify_attention.py, srt/models/muse_spark.py:548) |
| 4 | `nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 8.2 | 8.1-8.4 | 0.5 | 0.5 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/muse_spark.py:551) |
| 5 | `sglang::muse_spark_norm_residual_kernel` | 13 | 8x1x1 | 5.2 | 5.1-5.3 | 0.2 | 0.2 | attn boundary: post-attn norm + gated residual + pre-FFN norm (+ fp32 router input at <= 8 tokens) (FusedPostNormResidualPreNorm, kernels/ops/layernorm/muse_spark_norm_residual.py; srt/models/muse_spark.py:1273) |
| 6 | `nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT` | 13 | 2x64x1 | 26.6 | 26.4-27.3 | 0.4 | 0.4 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:1014) |
| 7 | `cutlass::Kernel2` | 560 | 1x1x52 | 32.0 | 31.7-32.8 | -26.4 | 308.1 | router logits GEMM, fp32 [32 x 8192], TF32 cuBLAS split-K 52 (MuseSpark1xRouter.forward -> F.linear, srt/models/muse_spark.py:274), side stream |
| 8 | `cublasLt::splitKreduce_kernel` | 13 | 128x1x1 | 2.0 | 1.9-2.1 | -5.6 | 0.0 | cuBLAS split-K reduce of the GEMM before it |
| 9 | `cublasLt::splitKreduce_kernel` | 560 | 1x1x1 | 3.9 | 3.8-4.0 | 3.8 | 0.3 | cuBLAS split-K reduce of the GEMM before it (side stream) |
| 10 | `sglang::muse_spark::routing_kernel` | 560 | 8x1x1 | 4.1 | 4.0-4.3 | -2.0 | -2.0 | fused routing: sigmoid + biased top-8 + renorm + scale (FusedMuseSparkRouting, kernels/ops/moe/muse_spark_routing.py, jit csrc/muse_spark/routing.cuh; srt/models/muse_spark.py:1031), side stream |
| 11 | `at::native::anon::vectorized_layer_norm_kernel` | 13 | 8x1x1 | 6.1 | 6.0-6.4 | 0.4 | 10.3 | pre-expert RMSNorm, torch F.rms_norm (MuseSpark1xRMSNorm.forward, srt/layers/muse_spark/muse_spark_layers.py:117, called from muse_spark_fp4_moe.py:604) |
| 12 | `sglang::anon::moe_kernel` | 13 | 132x1x1 | 210.7 | 186.1-228.3 | 0.4 | 0.4 | routed NVFP4 experts, one persistent kernel: gate/up GEMM + SiLU + down GEMM + post-expert norm + top-k weighted sum (muse_spark_nvfp4_experts, kernels/ops/moe/muse_spark_nvfp4_experts.py; srt/layers/muse_spark/muse_spark_fp4_moe.py:608) |
| 13 | `nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 26.0 | 25.8-27.0 | 0.8 | 0.8 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:932) |
| 14 | `sglang::muse_spark_norm_residual_kernel` | 13 | 8x1x1 | 4.1 | 4.0-4.3 | 0.0 | 0.0 | FFN boundary: post-FFN norm + gated residual + next layer's input norm (FusedPostNormResidualPreNorm; srt/models/muse_spark.py:1296) |

Sum of median durations 354.2 us; sum of positive gaps 7.9 us; median wall incl. leading gap 328.8 us; 15 launches; 125/125 instances share this sequence.

Memory floor at 3.0 TB/s:

| # | op | bytes MB | floor us | measured us | measured / floor |
|---|---|---|---|---|---|
| 1 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelL | 37.7 | 12.6 | 16.1 | 1.28x |
| 4 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/mu | 16.8 | 5.6 | 8.2 | 1.46x |
| 6 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispat | 67.1 | 22.4 | 26.6 | 1.19x |
| 7 | router logits GEMM, fp32 [32 x 8192], TF32 cuBLAS split-K 52 | 1.0 | 0.3 | 32.0 | 91.55x |
| 12 | routed NVFP4 experts, one persistent kernel (~28.8 distinct  | 815.3 | 271.8 | 210.7 | 0.78x |
| 13 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dis | 67.1 | 22.4 | 26.0 | 1.16x |

#### c1.json target layer 4 (sliding)

| # | kernel (demangled, shortened) | stream | grid | med us | p10-p90 | gap | same-stream gap | role / call site |
|---|---|---|---|---|---|---|---|---|
| 0 | `at::native::vectorized_elementwise_kernel` | 13 | 64x1x1 | 1.3 | 1.3-1.3 | 0.4 | 0.4 | fp32 -> bf16 copy of the residual stream for the DFlash aux hidden state (stream.to(operator_dtype), srt/models/muse_spark.py:1489; only the 5 captured layers of 62 in the real model) |
| 1 | `nvjet_sm90_tst_64x8_64x16_4x1_v_bz_splitK_TNT` | 13 | 4x18x1 | 15.9 | 15.7-16.6 | 0.5 | 0.5 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelLinear; srt/models/muse_spark.py:545) |
| 2 | `cublasLt::splitKreduce_kernel` | 13 | 72x1x1 | 2.0 | 1.9-2.0 | 0.0 | 0.0 | cuBLAS split-K reduce of the GEMM before it |
| 3 | `sglang::anon::lean8s_kernel` | 13 | 16x4x1 | 6.2 | 6.0-6.3 | 0.5 | 0.5 | fused verify attention: QK-norm + RoPE + FP8 KV store + attention + o-norm*sigmoid(gate) (lean8s; kernels/ops/attention/muse_spark_verify_attention.py, srt/models/muse_spark.py:548) |
| 4 | `nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 8.2 | 8.1-8.5 | 0.4 | 0.4 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/muse_spark.py:551) |
| 5 | `sglang::muse_spark_norm_residual_kernel` | 13 | 8x1x1 | 5.2 | 5.1-5.4 | 0.2 | 0.2 | attn boundary: post-attn norm + gated residual + pre-FFN norm (+ fp32 router input at <= 8 tokens) (FusedPostNormResidualPreNorm, kernels/ops/layernorm/muse_spark_norm_residual.py; srt/models/muse_spark.py:1273) |
| 6 | `nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT` | 13 | 2x64x1 | 26.8 | 26.6-27.5 | 0.5 | 0.5 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:1014) |
| 7 | `cutlass::Kernel2` | 560 | 1x1x52 | 31.9 | 30.3-32.7 | -26.6 | 290.5 | router logits GEMM, fp32 [32 x 8192], TF32 cuBLAS split-K 52 (MuseSpark1xRouter.forward -> F.linear, srt/models/muse_spark.py:274), side stream |
| 8 | `cublasLt::splitKreduce_kernel` | 13 | 128x1x1 | 2.0 | 2.0-2.2 | -5.3 | 0.0 | cuBLAS split-K reduce of the GEMM before it |
| 9 | `cublasLt::splitKreduce_kernel` | 560 | 1x1x1 | 3.1 | 3.1-3.3 | 3.5 | 0.3 | cuBLAS split-K reduce of the GEMM before it (side stream) |
| 10 | `sglang::muse_spark::routing_kernel` | 560 | 8x1x1 | 4.1 | 3.9-4.2 | -2.0 | -2.0 | fused routing: sigmoid + biased top-8 + renorm + scale (FusedMuseSparkRouting, kernels/ops/moe/muse_spark_routing.py, jit csrc/muse_spark/routing.cuh; srt/models/muse_spark.py:1031), side stream |
| 11 | `at::native::anon::vectorized_layer_norm_kernel` | 13 | 8x1x1 | 6.0 | 6.0-6.5 | 0.9 | 9.6 | pre-expert RMSNorm, torch F.rms_norm (MuseSpark1xRMSNorm.forward, srt/layers/muse_spark/muse_spark_layers.py:117, called from muse_spark_fp4_moe.py:604) |
| 12 | `sglang::anon::moe_kernel` | 13 | 132x1x1 | 184.4 | 165.9-197.3 | 0.4 | 0.4 | routed NVFP4 experts, one persistent kernel: gate/up GEMM + SiLU + down GEMM + post-expert norm + top-k weighted sum (muse_spark_nvfp4_experts, kernels/ops/moe/muse_spark_nvfp4_experts.py; srt/layers/muse_spark/muse_spark_fp4_moe.py:608) |
| 13 | `nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 25.9 | 25.8-27.0 | 0.8 | 0.8 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:932) |

Sum of median durations 323.2 us; sum of positive gaps 8.2 us; median wall incl. leading gap 297.9 us; 14 launches; 125/125 instances share this sequence.

Memory floor at 3.0 TB/s:

| # | op | bytes MB | floor us | measured us | measured / floor |
|---|---|---|---|---|---|
| 1 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelL | 37.7 | 12.6 | 15.9 | 1.27x |
| 4 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/mu | 16.8 | 5.6 | 8.2 | 1.47x |
| 6 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispat | 67.1 | 22.4 | 26.8 | 1.20x |
| 7 | router logits GEMM, fp32 [32 x 8192], TF32 cuBLAS split-K 52 | 1.0 | 0.3 | 31.9 | 91.28x |
| 12 | routed NVFP4 experts, one persistent kernel (~28.8 distinct  | 815.3 | 271.8 | 184.4 | 0.68x |
| 13 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dis | 67.1 | 22.4 | 25.9 | 1.16x |

### c4.json: 79 steady steps, median step period 9358.6 us, verify tokens 32

| part | launches | kernel us | positive gaps us | GPU idle us |
|---|---|---|---|---|
| draft graph | 134 | 4778.1 | 80.1 | 80.0 |
| eager between draft and target | 9 | 14.7 | 25.3 | 25.2 |
| target prologue | 9 | 28.4 | 20.6 | 18.8 |
| target layer 0 | 18 | 573.9 | 6.6 | 6.0 |
| target layer 1 | 18 | 599.1 | 6.0 | 5.4 |
| target layer 2 | 18 | 583.2 | 5.8 | 5.6 |
| target layer 3 | 18 | 567.5 | 5.7 | 5.5 |
| target layer 4 | 17 | 537.2 | 6.0 | 5.8 |
| target epilogue (in graph) | 14 | 1243.8 | 12.8 | 12.7 |
| eager overlapping target | 4 | 7.5 | 0.0 | 0.0 |
| eager tail after target | 37 | 396.3 | 106.3 | 53.0 |
| whole step (draft start -> last op) | 296 | 9300.2 | 275.7 | 218.5 |

#### c4.json target layer 0 (sliding)

| # | kernel (demangled, shortened) | stream | grid | med us | p10-p90 | gap | same-stream gap | role / call site |
|---|---|---|---|---|---|---|---|---|
| 0 | `at::native::vectorized_elementwise_kernel` | 13 | 256x1x1 | 1.6 | 1.5-1.6 | 0.4 | 0.4 | fp32 -> bf16 copy of the residual stream for the DFlash aux hidden state (stream.to(operator_dtype), srt/models/muse_spark.py:1489; only the 5 captured layers of 62 in the real model) |
| 1 | `nvjet_sm90_tst_64x32_64x16_4x1_v_bz_splitK_TNT` | 13 | 4x18x1 | 17.9 | 17.6-18.7 | 0.4 | 0.4 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelLinear; srt/models/muse_spark.py:545) |
| 2 | `cublasLt::splitKreduce_kernel` | 13 | 72x2x1 | 2.0 | 2.0-2.1 | 0.6 | 0.6 | cuBLAS split-K reduce of the GEMM before it |
| 3 | `sglang::anon::attn8_kernel` | 13 | 12x4x1 | 11.5 | 11.4-11.6 | 0.5 | 0.5 | fused verify attention: QK-norm + RoPE + FP8 KV store + attention + o-norm*sigmoid(gate) (attn8; kernels/ops/attention/muse_spark_verify_attention.py, srt/models/muse_spark.py:548) |
| 4 | `nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 9.0 | 8.9-9.2 | 0.4 | 0.4 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/muse_spark.py:551) |
| 5 | `sglang::muse_spark_norm_residual_kernel` | 13 | 32x1x1 | 4.1 | 4.0-4.3 | 0.2 | 0.2 | attn boundary: post-attn norm + gated residual + pre-FFN norm (+ fp32 router input at <= 8 tokens) (FusedPostNormResidualPreNorm, kernels/ops/layernorm/muse_spark_norm_residual.py; srt/models/muse_spark.py:1273) |
| 6 | `nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT` | 13 | 2x64x1 | 27.4 | 27.1-28.2 | 0.4 | 0.4 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:1014) |
| 7 | `nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN` | 554 | 1x6x1 | 29.9 | 29.2-30.6 | -27.1 | -27.1 | router logits, split-bf16 hi GEMM [32 x 8192] -> fp32 (MuseSpark1xRouter.forward_split2, srt/models/muse_spark.py:266), side stream |
| 8 | `cublasLt::splitKreduce_kernel` | 13 | 128x2x1 | 2.1 | 2.1-2.4 | -2.7 | 0.0 | cuBLAS split-K reduce of the GEMM before it |
| 9 | `cublasLt::splitKreduce_kernel` | 554 | 1x2x1 | 2.0 | 2.0-2.2 | 0.6 | 0.0 | cuBLAS split-K reduce of the GEMM before it (side stream) |
| 10 | `nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN` | 554 | 1x6x1 | 4.4 | 4.4-4.4 | 0.4 | 0.4 | router logits, split-bf16 lo GEMM [32 x 8192] -> fp32 (MuseSpark1xRouter.forward_split2, srt/models/muse_spark.py:267), side stream |
| 11 | `cublasLt::splitKreduce_kernel` | 554 | 1x2x1 | 1.9 | 1.8-1.9 | 0.2 | 0.2 | cuBLAS split-K reduce of the GEMM before it (side stream) |
| 12 | `at::native::vectorized_elementwise_kernel` | 554 | 1x1x1 | 1.1 | 1.1-1.2 | 0.4 | 0.4 | router split2 accumulate acc += lo (MuseSpark1xRouter.forward_split2, srt/models/muse_spark.py:267), side stream |
| 13 | `sglang::muse_spark::routing_kernel` | 554 | 32x1x1 | 2.6 | 2.6-2.8 | 0.2 | 0.2 | fused routing: sigmoid + biased top-8 + renorm + scale (FusedMuseSparkRouting, kernels/ops/moe/muse_spark_routing.py, jit csrc/muse_spark/routing.cuh; srt/models/muse_spark.py:1031), side stream |
| 14 | `at::native::anon::vectorized_layer_norm_kernel` | 13 | 32x1x1 | 6.1 | 5.9-6.4 | 0.4 | 14.4 | pre-expert RMSNorm, torch F.rms_norm (MuseSpark1xRMSNorm.forward, srt/layers/muse_spark/muse_spark_layers.py:117, called from muse_spark_fp4_moe.py:604) |
| 15 | `sglang::anon::moe_kernel` | 13 | 132x1x1 | 419.0 | 396.9-450.8 | 0.4 | 0.4 | routed NVFP4 experts, one persistent kernel: gate/up GEMM + SiLU + down GEMM + post-expert norm + top-k weighted sum (muse_spark_nvfp4_experts, kernels/ops/moe/muse_spark_nvfp4_experts.py; srt/layers/muse_spark/muse_spark_fp4_moe.py:608) |
| 16 | `nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 26.0 | 25.7-26.7 | 0.6 | 0.6 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:932) |
| 17 | `sglang::muse_spark_norm_residual_kernel` | 13 | 32x1x1 | 4.8 | 4.5-4.9 | 0.0 | 0.0 | FFN boundary: post-FFN norm + gated residual + next layer's input norm (FusedPostNormResidualPreNorm; srt/models/muse_spark.py:1296) |

Sum of median durations 573.4 us; sum of positive gaps 6.3 us; median wall incl. leading gap 550.7 us; 18 launches; 79/79 instances share this sequence.

Memory floor at 3.0 TB/s:

| # | op | bytes MB | floor us | measured us | measured / floor |
|---|---|---|---|---|---|
| 1 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelL | 37.7 | 12.6 | 17.9 | 1.42x |
| 4 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/mu | 16.8 | 5.6 | 9.0 | 1.61x |
| 6 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispat | 67.1 | 22.4 | 27.4 | 1.22x |
| 7 | router logits, split-bf16 hi GEMM [32 x 8192] -> fp32 (MuseS | 0.5 | 0.2 | 29.9 | 170.84x |
| 10 | router logits, split-bf16 lo GEMM [32 x 8192] -> fp32 (MuseS | 0.5 | 0.2 | 4.4 | 25.27x |
| 15 | routed NVFP4 experts, one persistent kernel (~32.0 distinct  | 905.9 | 302.0 | 419.0 | 1.39x |
| 16 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dis | 67.1 | 22.4 | 26.0 | 1.16x |

#### c4.json target layer 1 (full attention)

| # | kernel (demangled, shortened) | stream | grid | med us | p10-p90 | gap | same-stream gap | role / call site |
|---|---|---|---|---|---|---|---|---|
| 0 | `at::native::vectorized_elementwise_kernel` | 13 | 256x1x1 | 1.5 | 1.5-1.6 | 0.4 | 0.4 | fp32 -> bf16 copy of the residual stream for the DFlash aux hidden state (stream.to(operator_dtype), srt/models/muse_spark.py:1489; only the 5 captured layers of 62 in the real model) |
| 1 | `nvjet_sm90_tst_64x32_64x16_4x1_v_bz_splitK_TNT` | 13 | 4x18x1 | 16.6 | 16.4-17.2 | 0.5 | 0.5 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelLinear; srt/models/muse_spark.py:545) |
| 2 | `cublasLt::splitKreduce_kernel` | 13 | 72x2x1 | 2.1 | 2.0-2.2 | 0.0 | 0.0 | cuBLAS split-K reduce of the GEMM before it |
| 3 | `sglang::anon::attn8w_kernel` | 13 | 2x64x1 | 32.1 | 31.1-33.2 | 0.4 | 0.4 | fused verify attention: QK-norm + RoPE + FP8 KV store + attention + o-norm*sigmoid(gate) (attn8w; kernels/ops/attention/muse_spark_verify_attention.py, srt/models/muse_spark.py:548) |
| 4 | `nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 8.8 | 8.6-9.0 | 0.5 | 0.5 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/muse_spark.py:551) |
| 5 | `sglang::muse_spark_norm_residual_kernel` | 13 | 32x1x1 | 4.1 | 4.0-4.3 | 0.2 | 0.2 | attn boundary: post-attn norm + gated residual + pre-FFN norm (+ fp32 router input at <= 8 tokens) (FusedPostNormResidualPreNorm, kernels/ops/layernorm/muse_spark_norm_residual.py; srt/models/muse_spark.py:1273) |
| 6 | `nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT` | 13 | 2x64x1 | 27.7 | 27.5-28.4 | 0.4 | 0.4 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:1014) |
| 7 | `nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN` | 554 | 1x6x1 | 30.2 | 28.2-30.9 | -27.5 | 525.2 | router logits, split-bf16 hi GEMM [32 x 8192] -> fp32 (MuseSpark1xRouter.forward_split2, srt/models/muse_spark.py:266), side stream |
| 8 | `cublasLt::splitKreduce_kernel` | 13 | 128x2x1 | 2.2 | 2.1-2.3 | -2.8 | 0.0 | cuBLAS split-K reduce of the GEMM before it |
| 9 | `cublasLt::splitKreduce_kernel` | 554 | 1x2x1 | 2.1 | 2.0-2.2 | 0.6 | 0.0 | cuBLAS split-K reduce of the GEMM before it (side stream) |
| 10 | `nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN` | 554 | 1x6x1 | 4.4 | 4.4-4.5 | 0.4 | 0.4 | router logits, split-bf16 lo GEMM [32 x 8192] -> fp32 (MuseSpark1xRouter.forward_split2, srt/models/muse_spark.py:267), side stream |
| 11 | `cublasLt::splitKreduce_kernel` | 554 | 1x2x1 | 1.9 | 1.9-2.0 | 0.1 | 0.1 | cuBLAS split-K reduce of the GEMM before it (side stream) |
| 12 | `at::native::vectorized_elementwise_kernel` | 554 | 1x1x1 | 1.1 | 1.1-1.2 | 0.4 | 0.4 | router split2 accumulate acc += lo (MuseSpark1xRouter.forward_split2, srt/models/muse_spark.py:267), side stream |
| 13 | `sglang::muse_spark::routing_kernel` | 554 | 32x1x1 | 2.6 | 2.6-2.8 | 0.2 | 0.2 | fused routing: sigmoid + biased top-8 + renorm + scale (FusedMuseSparkRouting, kernels/ops/moe/muse_spark_routing.py, jit csrc/muse_spark/routing.cuh; srt/models/muse_spark.py:1031), side stream |
| 14 | `at::native::anon::vectorized_layer_norm_kernel` | 13 | 32x1x1 | 6.1 | 6.0-6.3 | 0.4 | 14.4 | pre-expert RMSNorm, torch F.rms_norm (MuseSpark1xRMSNorm.forward, srt/layers/muse_spark/muse_spark_layers.py:117, called from muse_spark_fp4_moe.py:604) |
| 15 | `sglang::anon::moe_kernel` | 13 | 132x1x1 | 423.6 | 405.2-450.8 | 0.4 | 0.4 | routed NVFP4 experts, one persistent kernel: gate/up GEMM + SiLU + down GEMM + post-expert norm + top-k weighted sum (muse_spark_nvfp4_experts, kernels/ops/moe/muse_spark_nvfp4_experts.py; srt/layers/muse_spark/muse_spark_fp4_moe.py:608) |
| 16 | `nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 26.4 | 26.1-27.3 | 0.6 | 0.6 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:932) |
| 17 | `sglang::muse_spark_norm_residual_kernel` | 13 | 32x1x1 | 4.8 | 4.6-5.0 | 0.0 | 0.0 | FFN boundary: post-FFN norm + gated residual + next layer's input norm (FusedPostNormResidualPreNorm; srt/models/muse_spark.py:1296) |

Sum of median durations 598.5 us; sum of positive gaps 5.8 us; median wall incl. leading gap 575.3 us; 18 launches; 79/79 instances share this sequence.

Memory floor at 3.0 TB/s:

| # | op | bytes MB | floor us | measured us | measured / floor |
|---|---|---|---|---|---|
| 1 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelL | 37.7 | 12.6 | 16.6 | 1.32x |
| 4 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/mu | 16.8 | 5.6 | 8.8 | 1.57x |
| 6 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispat | 67.1 | 22.4 | 27.7 | 1.24x |
| 7 | router logits, split-bf16 hi GEMM [32 x 8192] -> fp32 (MuseS | 0.5 | 0.2 | 30.2 | 173.02x |
| 10 | router logits, split-bf16 lo GEMM [32 x 8192] -> fp32 (MuseS | 0.5 | 0.2 | 4.4 | 25.27x |
| 15 | routed NVFP4 experts, one persistent kernel (~32.0 distinct  | 905.9 | 302.0 | 423.6 | 1.40x |
| 16 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dis | 67.1 | 22.4 | 26.4 | 1.18x |

#### c4.json target layer 2 (sliding)

| # | kernel (demangled, shortened) | stream | grid | med us | p10-p90 | gap | same-stream gap | role / call site |
|---|---|---|---|---|---|---|---|---|
| 0 | `at::native::vectorized_elementwise_kernel` | 13 | 256x1x1 | 1.5 | 1.5-1.6 | 0.4 | 0.4 | fp32 -> bf16 copy of the residual stream for the DFlash aux hidden state (stream.to(operator_dtype), srt/models/muse_spark.py:1489; only the 5 captured layers of 62 in the real model) |
| 1 | `nvjet_sm90_tst_64x32_64x16_4x1_v_bz_splitK_TNT` | 13 | 4x18x1 | 16.6 | 16.4-17.4 | 0.5 | 0.5 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelLinear; srt/models/muse_spark.py:545) |
| 2 | `cublasLt::splitKreduce_kernel` | 13 | 72x2x1 | 2.2 | 2.1-2.2 | 0.1 | 0.1 | cuBLAS split-K reduce of the GEMM before it |
| 3 | `sglang::anon::attn8_kernel` | 13 | 12x4x1 | 11.6 | 11.5-11.7 | 0.5 | 0.5 | fused verify attention: QK-norm + RoPE + FP8 KV store + attention + o-norm*sigmoid(gate) (attn8; kernels/ops/attention/muse_spark_verify_attention.py, srt/models/muse_spark.py:548) |
| 4 | `nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 8.6 | 8.5-8.8 | 0.4 | 0.4 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/muse_spark.py:551) |
| 5 | `sglang::muse_spark_norm_residual_kernel` | 13 | 32x1x1 | 4.1 | 4.0-4.2 | 0.2 | 0.2 | attn boundary: post-attn norm + gated residual + pre-FFN norm (+ fp32 router input at <= 8 tokens) (FusedPostNormResidualPreNorm, kernels/ops/layernorm/muse_spark_norm_residual.py; srt/models/muse_spark.py:1273) |
| 6 | `nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT` | 13 | 2x64x1 | 27.3 | 27.1-28.0 | 0.5 | 0.5 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:1014) |
| 7 | `nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN` | 554 | 1x6x1 | 29.6 | 29.3-30.2 | -27.0 | 510.9 | router logits, split-bf16 hi GEMM [32 x 8192] -> fp32 (MuseSpark1xRouter.forward_split2, srt/models/muse_spark.py:266), side stream |
| 8 | `cublasLt::splitKreduce_kernel` | 13 | 128x2x1 | 2.2 | 2.1-2.3 | -2.5 | 0.0 | cuBLAS split-K reduce of the GEMM before it |
| 9 | `cublasLt::splitKreduce_kernel` | 554 | 1x2x1 | 2.1 | 2.0-2.2 | 0.2 | 0.0 | cuBLAS split-K reduce of the GEMM before it (side stream) |
| 10 | `nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN` | 554 | 1x6x1 | 4.5 | 4.4-4.5 | 0.4 | 0.4 | router logits, split-bf16 lo GEMM [32 x 8192] -> fp32 (MuseSpark1xRouter.forward_split2, srt/models/muse_spark.py:267), side stream |
| 11 | `cublasLt::splitKreduce_kernel` | 554 | 1x2x1 | 1.9 | 1.9-2.0 | 0.2 | 0.2 | cuBLAS split-K reduce of the GEMM before it (side stream) |
| 12 | `at::native::vectorized_elementwise_kernel` | 554 | 1x1x1 | 1.2 | 1.2-1.2 | 0.4 | 0.4 | router split2 accumulate acc += lo (MuseSpark1xRouter.forward_split2, srt/models/muse_spark.py:267), side stream |
| 13 | `sglang::muse_spark::routing_kernel` | 554 | 32x1x1 | 2.7 | 2.6-2.8 | 0.2 | 0.2 | fused routing: sigmoid + biased top-8 + renorm + scale (FusedMuseSparkRouting, kernels/ops/moe/muse_spark_routing.py, jit csrc/muse_spark/routing.cuh; srt/models/muse_spark.py:1031), side stream |
| 14 | `at::native::anon::vectorized_layer_norm_kernel` | 13 | 32x1x1 | 6.1 | 6.0-6.4 | 0.4 | 14.4 | pre-expert RMSNorm, torch F.rms_norm (MuseSpark1xRMSNorm.forward, srt/layers/muse_spark/muse_spark_layers.py:117, called from muse_spark_fp4_moe.py:604) |
| 15 | `sglang::anon::moe_kernel` | 13 | 132x1x1 | 429.3 | 411.4-453.4 | 0.4 | 0.4 | routed NVFP4 experts, one persistent kernel: gate/up GEMM + SiLU + down GEMM + post-expert norm + top-k weighted sum (muse_spark_nvfp4_experts, kernels/ops/moe/muse_spark_nvfp4_experts.py; srt/layers/muse_spark/muse_spark_fp4_moe.py:608) |
| 16 | `nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 26.5 | 26.2-27.2 | 0.6 | 0.6 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:932) |
| 17 | `sglang::muse_spark_norm_residual_kernel` | 13 | 32x1x1 | 4.8 | 4.5-5.0 | 0.0 | 0.0 | FFN boundary: post-FFN norm + gated residual + next layer's input norm (FusedPostNormResidualPreNorm; srt/models/muse_spark.py:1296) |

Sum of median durations 582.5 us; sum of positive gaps 5.5 us; median wall incl. leading gap 559.5 us; 18 launches; 79/79 instances share this sequence.

Memory floor at 3.0 TB/s:

| # | op | bytes MB | floor us | measured us | measured / floor |
|---|---|---|---|---|---|
| 1 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelL | 37.7 | 12.6 | 16.6 | 1.32x |
| 4 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/mu | 16.8 | 5.6 | 8.6 | 1.54x |
| 6 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispat | 67.1 | 22.4 | 27.3 | 1.22x |
| 7 | router logits, split-bf16 hi GEMM [32 x 8192] -> fp32 (MuseS | 0.5 | 0.2 | 29.6 | 169.36x |
| 10 | router logits, split-bf16 lo GEMM [32 x 8192] -> fp32 (MuseS | 0.5 | 0.2 | 4.5 | 25.63x |
| 15 | routed NVFP4 experts, one persistent kernel (~32.0 distinct  | 905.9 | 302.0 | 429.3 | 1.42x |
| 16 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dis | 67.1 | 22.4 | 26.5 | 1.18x |

#### c4.json target layer 3 (sliding)

| # | kernel (demangled, shortened) | stream | grid | med us | p10-p90 | gap | same-stream gap | role / call site |
|---|---|---|---|---|---|---|---|---|
| 0 | `at::native::vectorized_elementwise_kernel` | 13 | 256x1x1 | 1.5 | 1.5-1.6 | 0.4 | 0.4 | fp32 -> bf16 copy of the residual stream for the DFlash aux hidden state (stream.to(operator_dtype), srt/models/muse_spark.py:1489; only the 5 captured layers of 62 in the real model) |
| 1 | `nvjet_sm90_tst_64x32_64x16_4x1_v_bz_splitK_TNT` | 13 | 4x18x1 | 16.6 | 16.4-16.9 | 0.4 | 0.4 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelLinear; srt/models/muse_spark.py:545) |
| 2 | `cublasLt::splitKreduce_kernel` | 13 | 72x2x1 | 2.0 | 2.0-2.1 | 0.0 | 0.0 | cuBLAS split-K reduce of the GEMM before it |
| 3 | `sglang::anon::attn8_kernel` | 13 | 12x4x1 | 11.5 | 11.4-11.7 | 0.5 | 0.5 | fused verify attention: QK-norm + RoPE + FP8 KV store + attention + o-norm*sigmoid(gate) (attn8; kernels/ops/attention/muse_spark_verify_attention.py, srt/models/muse_spark.py:548) |
| 4 | `nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 8.6 | 8.5-8.8 | 0.4 | 0.4 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/muse_spark.py:551) |
| 5 | `sglang::muse_spark_norm_residual_kernel` | 13 | 32x1x1 | 4.0 | 3.9-4.2 | 0.2 | 0.2 | attn boundary: post-attn norm + gated residual + pre-FFN norm (+ fp32 router input at <= 8 tokens) (FusedPostNormResidualPreNorm, kernels/ops/layernorm/muse_spark_norm_residual.py; srt/models/muse_spark.py:1273) |
| 6 | `nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT` | 13 | 2x64x1 | 27.3 | 27.1-28.1 | 0.5 | 0.5 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:1014) |
| 7 | `nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN` | 554 | 1x6x1 | 29.6 | 29.2-30.3 | -27.0 | 515.7 | router logits, split-bf16 hi GEMM [32 x 8192] -> fp32 (MuseSpark1xRouter.forward_split2, srt/models/muse_spark.py:266), side stream |
| 8 | `cublasLt::splitKreduce_kernel` | 13 | 128x2x1 | 2.1 | 2.1-2.3 | -2.5 | 0.0 | cuBLAS split-K reduce of the GEMM before it |
| 9 | `cublasLt::splitKreduce_kernel` | 554 | 1x2x1 | 2.1 | 2.0-2.2 | 0.3 | 0.0 | cuBLAS split-K reduce of the GEMM before it (side stream) |
| 10 | `nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN` | 554 | 1x6x1 | 4.4 | 4.4-4.8 | 0.4 | 0.4 | router logits, split-bf16 lo GEMM [32 x 8192] -> fp32 (MuseSpark1xRouter.forward_split2, srt/models/muse_spark.py:267), side stream |
| 11 | `cublasLt::splitKreduce_kernel` | 554 | 1x2x1 | 1.9 | 1.9-2.0 | 0.2 | 0.2 | cuBLAS split-K reduce of the GEMM before it (side stream) |
| 12 | `at::native::vectorized_elementwise_kernel` | 554 | 1x1x1 | 1.1 | 1.1-1.2 | 0.4 | 0.4 | router split2 accumulate acc += lo (MuseSpark1xRouter.forward_split2, srt/models/muse_spark.py:267), side stream |
| 13 | `sglang::muse_spark::routing_kernel` | 554 | 32x1x1 | 2.6 | 2.6-2.8 | 0.2 | 0.2 | fused routing: sigmoid + biased top-8 + renorm + scale (FusedMuseSparkRouting, kernels/ops/moe/muse_spark_routing.py, jit csrc/muse_spark/routing.cuh; srt/models/muse_spark.py:1031), side stream |
| 14 | `at::native::anon::vectorized_layer_norm_kernel` | 13 | 32x1x1 | 6.1 | 6.0-6.2 | 0.4 | 14.3 | pre-expert RMSNorm, torch F.rms_norm (MuseSpark1xRMSNorm.forward, srt/layers/muse_spark/muse_spark_layers.py:117, called from muse_spark_fp4_moe.py:604) |
| 15 | `sglang::anon::moe_kernel` | 13 | 132x1x1 | 414.5 | 330.5-426.8 | 0.4 | 0.4 | routed NVFP4 experts, one persistent kernel: gate/up GEMM + SiLU + down GEMM + post-expert norm + top-k weighted sum (muse_spark_nvfp4_experts, kernels/ops/moe/muse_spark_nvfp4_experts.py; srt/layers/muse_spark/muse_spark_fp4_moe.py:608) |
| 16 | `nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 26.5 | 26.2-27.3 | 0.7 | 0.7 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:932) |
| 17 | `sglang::muse_spark_norm_residual_kernel` | 13 | 32x1x1 | 4.6 | 4.4-4.8 | 0.0 | 0.0 | FFN boundary: post-FFN norm + gated residual + next layer's input norm (FusedPostNormResidualPreNorm; srt/models/muse_spark.py:1296) |

Sum of median durations 567.1 us; sum of positive gaps 5.5 us; median wall incl. leading gap 544.0 us; 18 launches; 79/79 instances share this sequence.

Memory floor at 3.0 TB/s:

| # | op | bytes MB | floor us | measured us | measured / floor |
|---|---|---|---|---|---|
| 1 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelL | 37.7 | 12.6 | 16.6 | 1.32x |
| 4 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/mu | 16.8 | 5.6 | 8.6 | 1.53x |
| 6 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispat | 67.1 | 22.4 | 27.3 | 1.22x |
| 7 | router logits, split-bf16 hi GEMM [32 x 8192] -> fp32 (MuseS | 0.5 | 0.2 | 29.6 | 169.54x |
| 10 | router logits, split-bf16 lo GEMM [32 x 8192] -> fp32 (MuseS | 0.5 | 0.2 | 4.4 | 25.27x |
| 15 | routed NVFP4 experts, one persistent kernel (~32.0 distinct  | 905.9 | 302.0 | 414.5 | 1.37x |
| 16 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dis | 67.1 | 22.4 | 26.5 | 1.18x |

#### c4.json target layer 4 (sliding)

| # | kernel (demangled, shortened) | stream | grid | med us | p10-p90 | gap | same-stream gap | role / call site |
|---|---|---|---|---|---|---|---|---|
| 0 | `at::native::vectorized_elementwise_kernel` | 13 | 256x1x1 | 1.6 | 1.5-1.7 | 0.4 | 0.4 | fp32 -> bf16 copy of the residual stream for the DFlash aux hidden state (stream.to(operator_dtype), srt/models/muse_spark.py:1489; only the 5 captured layers of 62 in the real model) |
| 1 | `nvjet_sm90_tst_64x32_64x16_4x1_v_bz_splitK_TNT` | 13 | 4x18x1 | 16.7 | 16.5-17.4 | 0.4 | 0.4 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelLinear; srt/models/muse_spark.py:545) |
| 2 | `cublasLt::splitKreduce_kernel` | 13 | 72x2x1 | 2.1 | 2.1-2.2 | 0.0 | 0.0 | cuBLAS split-K reduce of the GEMM before it |
| 3 | `sglang::anon::attn8_kernel` | 13 | 12x4x1 | 11.6 | 11.5-11.7 | 0.5 | 0.5 | fused verify attention: QK-norm + RoPE + FP8 KV store + attention + o-norm*sigmoid(gate) (attn8; kernels/ops/attention/muse_spark_verify_attention.py, srt/models/muse_spark.py:548) |
| 4 | `nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 8.7 | 8.6-9.2 | 0.4 | 0.4 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/muse_spark.py:551) |
| 5 | `sglang::muse_spark_norm_residual_kernel` | 13 | 32x1x1 | 4.1 | 4.0-4.3 | 0.2 | 0.2 | attn boundary: post-attn norm + gated residual + pre-FFN norm (+ fp32 router input at <= 8 tokens) (FusedPostNormResidualPreNorm, kernels/ops/layernorm/muse_spark_norm_residual.py; srt/models/muse_spark.py:1273) |
| 6 | `nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT` | 13 | 2x64x1 | 27.6 | 27.4-28.5 | 0.5 | 0.5 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:1014) |
| 7 | `nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN` | 554 | 1x6x1 | 29.9 | 29.6-30.8 | -27.4 | 501.3 | router logits, split-bf16 hi GEMM [32 x 8192] -> fp32 (MuseSpark1xRouter.forward_split2, srt/models/muse_spark.py:266), side stream |
| 8 | `cublasLt::splitKreduce_kernel` | 13 | 128x2x1 | 2.2 | 2.1-2.4 | -2.5 | 0.0 | cuBLAS split-K reduce of the GEMM before it |
| 9 | `cublasLt::splitKreduce_kernel` | 554 | 1x2x1 | 2.1 | 2.0-2.3 | 0.2 | 0.0 | cuBLAS split-K reduce of the GEMM before it (side stream) |
| 10 | `nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN` | 554 | 1x6x1 | 4.4 | 4.4-4.5 | 0.4 | 0.4 | router logits, split-bf16 lo GEMM [32 x 8192] -> fp32 (MuseSpark1xRouter.forward_split2, srt/models/muse_spark.py:267), side stream |
| 11 | `cublasLt::splitKreduce_kernel` | 554 | 1x2x1 | 1.9 | 1.9-2.0 | 0.2 | 0.2 | cuBLAS split-K reduce of the GEMM before it (side stream) |
| 12 | `at::native::vectorized_elementwise_kernel` | 554 | 1x1x1 | 1.2 | 1.2-1.3 | 0.4 | 0.4 | router split2 accumulate acc += lo (MuseSpark1xRouter.forward_split2, srt/models/muse_spark.py:267), side stream |
| 13 | `sglang::muse_spark::routing_kernel` | 554 | 32x1x1 | 2.7 | 2.6-2.8 | 0.2 | 0.2 | fused routing: sigmoid + biased top-8 + renorm + scale (FusedMuseSparkRouting, kernels/ops/moe/muse_spark_routing.py, jit csrc/muse_spark/routing.cuh; srt/models/muse_spark.py:1031), side stream |
| 14 | `at::native::anon::vectorized_layer_norm_kernel` | 13 | 32x1x1 | 6.1 | 6.0-6.3 | 0.8 | 14.7 | pre-expert RMSNorm, torch F.rms_norm (MuseSpark1xRMSNorm.forward, srt/layers/muse_spark/muse_spark_layers.py:117, called from muse_spark_fp4_moe.py:604) |
| 15 | `sglang::anon::moe_kernel` | 13 | 132x1x1 | 387.4 | 326.5-422.7 | 0.4 | 0.4 | routed NVFP4 experts, one persistent kernel: gate/up GEMM + SiLU + down GEMM + post-expert norm + top-k weighted sum (muse_spark_nvfp4_experts, kernels/ops/moe/muse_spark_nvfp4_experts.py; srt/layers/muse_spark/muse_spark_fp4_moe.py:608) |
| 16 | `nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT` | 13 | 2x64x1 | 26.3 | 26.1-26.9 | 0.6 | 0.6 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dispatch -> F.linear; srt/models/muse_spark.py:932) |

Sum of median durations 536.6 us; sum of positive gaps 5.6 us; median wall incl. leading gap 513.6 us; 17 launches; 79/79 instances share this sequence.

Memory floor at 3.0 TB/s:

| # | op | bytes MB | floor us | measured us | measured / floor |
|---|---|---|---|---|---|
| 1 | QKV+o-gate projection, bf16 [2304 x 8192] (QKVOGateParallelL | 37.7 | 12.6 | 16.7 | 1.33x |
| 4 | o_proj, bf16 [8192 x 1024] (RowParallelLinear; srt/models/mu | 16.8 | 5.6 | 8.7 | 1.56x |
| 6 | pooler pre_expert_proj, bf16 [4096 x 8192] (bf16_gemm_dispat | 67.1 | 22.4 | 27.6 | 1.23x |
| 7 | router logits, split-bf16 hi GEMM [32 x 8192] -> fp32 (MuseS | 0.5 | 0.2 | 29.9 | 171.02x |
| 10 | router logits, split-bf16 lo GEMM [32 x 8192] -> fp32 (MuseS | 0.5 | 0.2 | 4.4 | 25.45x |
| 15 | routed NVFP4 experts, one persistent kernel (~32.0 distinct  | 905.9 | 302.0 | 387.4 | 1.28x |
| 16 | unpooler post_expert_proj, bf16 [8192 x 4096] (bf16_gemm_dis | 67.1 | 22.4 | 26.3 | 1.17x |
