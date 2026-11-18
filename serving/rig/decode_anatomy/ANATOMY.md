# Decode-step anatomy: DFlash draft + 8-token target verify (snap-K, rank32 model, TP1, H100)

Captured 2026-11-14 14:46 UTC. Tree `/work/serving/snap-K` (patch-K snapshot, sha 4c01db61dfedfbb5), model
`models/muse-L5-rank32` (one TP rank's shapes: 16 q heads / 2 KV heads, 32 local experts top-8, hidden 8192, expert
width 4096; layers sliding, full, sliding, sliding, sliding) + `models/dflash-L5`, dummy weights, simulated acceptance
4.05 (`fixed`), judge flags from `launch.sh`, CUDA graphs on. All durations are medians over steady decode steps.
**Measured** = read from the nsys trace. **Inferred** = from reading the code or arithmetic, not measured.

## 0. Status first

- **Patched paths are active (measured).** Every target-verify graph replay contains exactly 5 fused verify attention
  kernels (`sglang::(anon)::lean8s_kernel` on sliding layers at 1 request, `attn8_kernel` on sliding layers at 4
  requests; `attn8_kernel` / `attn8w_kernel` on the full layer at 1 / 4 requests) and no FA3, `store_kvcache`,
  QK-norm or norm-gate kernels. The server log has 40 `verify attention kernel:` plan lines (requests 1-24, window
  2048 and 0) and 0 tracebacks. The experts run as one `sglang::(anon)::moe_kernel` per layer (from
  `kernels/jit/csrc/muse_spark/nvfp4_experts.cuh`, the `muse_spark_nvfp4_experts` JIT module; grid 132x1x1, 384
  threads, persistent). The server log has no line naming that module, so it is identified by the kernel symbol; no
  Marlin kernels appear.
- **The profile sees inside graph replays (measured).** With `--cuda-graph-trace=node` each target-verify replay
  shows 97 kernel nodes (1 request, graphId 833) / 112 (4 requests, graphId 824), each draft replay 132 / 134.
  Kernels are grouped per replay by the correlationId of their `cudaGraphLaunch`.
- **Not on a custom kernel (measured):** the MoE router. On H100, `MuseSpark1xRouter.forward` (`muse_spark.py:270`)
  runs fp32 logits through cuBLAS (`router_gemv_cute` is SM100-only, and the in-tree `muse_spark_router_gemm` JIT op is
  registered but never called by the model). At 8 tokens that is a TF32 `cutlass_80_tensorop_s1688gemm` with split-K 52
  plus a reduce. At 32 tokens it is the split-bf16 path (`forward_split2`, `muse_spark.py:263`): two GEMMs, two reduces
  and an add.

## 1. Commands run

```
# capture (host): queues for an idle rig, one server under nsys, two nsys windows in the same session
rig/decode_anatomy/run_anatomy.sh /work/serving/snap-K
#   = PORT=30123 RIG_WRAP="nsys launch --session-new=anat$$ -t cuda,nvtx --cuda-graph-trace=node" MODEL_SUFFIX=-rank32 \
#       EXTRA_ENV="RIG_LOG_VERIFY_ATTN=1" LOG=.../decode_anatomy/server.log ./launch.sh 1 5 /work/serving/snap-K
#     warm-up (untraced): agentic_load.py --conversations 4 --turns 2 --first-tokens 9000 --turn-tokens 800 --max-tokens 96 --seed 7
#     c1: nsys start -o decode_anatomy/c1 --sample=none --cpuctxsw=none; agentic_load.py --conversations 1 --turns 6 --seed 11 (same sizes); sleep 3; nsys stop
#     c4: same with --conversations 4 --turns 4 --seed 13
#     ctl.sh stop; nsys export --type=sqlite c1/c4
# analysis (host)
python3 analyze.py c1.sqlite --json c1.json > c1.analysis.txt    # steps, per-layer medians, chains, totals
python3 analyze.py c4.sqlite --json c4.json > c4.analysis.txt
python3 report.py c1.json c4.json > tables.md                   # role-annotated tables + memory floors
```

Load seen by the server (measured, `load-c1.out` / `load-c4.out`): prompts 9.3k-14k tokens (cached prefix + ~800 new per
turn), 96 output tokens. c1: 498 tok/s per request; c4: 389 tok/s per request. Steady steps kept: **125** at 1 request
(verify batch 8 tokens) and **79** at 4 requests (32 tokens). A step is draft replay start to next draft replay start.
The first 3 steps after any non-decode activity are dropped, and so are steps whose period is more than 1.5x the median.
The server was stopped right after the capture (`ctl.sh stop`; GPU back to 4 MiB, no sglang processes).

Columns: **gap** = start minus the end of the previous op in start order (negative = overlap: a side stream or PDL).
**same-stream gap** = start minus the end of the previous op on the same stream; for a main-stream op this is its
critical-path wait. **idle** = time the GPU ran nothing before the op.

## 2. Rig vs a real TP8 rank (inferred from code; read before using absolute numbers)

The per-layer kernel sequence below is the TP1 sequence. A real EP8/TP8 rank differs in five ways:
1. **The experts kernel does about 4x more work here.** This model routes top-8 of its 32 experts, so each token hits
   8 local experts. A real rank routes top-8 of 256, so a token hits about 1 local expert. At 8 tokens that is about 7
   distinct local experts on a real rank vs about 23-29 here. At 32 tokens it is about 20 vs 32.
2. **The pooler and unpooler read 8x a real rank's weight bytes here.** At TP 4/8 on Hopper the pooler is
   `gemm_ag` (`muse_spark.py:1012`; a 1/8 weight slice, 8.4 MB, plus a multicast all-gather kernel). The unpooler is
   `gemm_local` with the gather fused into the FFN boundary (`all_gather_norm_residual`, `muse_spark.py:1285`). At TP1
   both are full 67 MB GEMMs.
3. **The collectives are missing.** At TP8 there is an o_proj all-reduce and an expert-output all-reduce before the
   unpooler (`_reduce_and_unpool`, `muse_spark.py:919`), plus the pooler all-gather. TP1 has none.
4. **The drafter, the target LM head and the draft KV materialization GEMMs are 8x a real rank's.**
5. **The aux-hidden cast runs in every layer here.** It is the first kernel of each layer, the fp32 to bf16 copy for
   DFlash (`muse_spark.py:1489`), and it runs because all 5 layers here are DFlash capture layers. In the 62-layer
   model only 5 layers capture.

Consequence: at a real rank the weight-streaming kernels shrink (the experts by about 4x, the pooler and unpooler by
8x) while the small kernels and the router stall do not. The latency-bound share of a layer is therefore much larger
there than the TP1 percentages below suggest.


## 3. Per-step totals (measured)

Medians over steps. kernel us = sum of kernel durations, so the side-stream router kernels are counted even where they
overlap the main stream. idle us = time the GPU ran nothing.

| part | launches 1 req | kernel us 1 req | GPU idle us 1 req | launches 4 req | kernel us 4 req | GPU idle us 4 req |
|---|---|---|---|---|---|---|
| draft graph (drafter 5 layers + draft head + selector) | 132 | 4633 | 79 | 134 | 4778 | 80 |
| eager between draft and target graphs (verify input / metadata prep) | 9 | 13.5 | 24.9 | 9 | 14.7 | 25.2 |
| target prologue in graph (embed, embed norm, fp32 cast, layer-0 input norm) | 9 | 31.1 | 18.8 | 9 | 28.4 | 18.8 |
| target layer 0 (sliding) | 15 | 347.6 | 5.3 | 18 | 573.9 | 6.0 |
| target layer 1 (full) | 15 | 375.2 | 4.6 | 18 | 599.1 | 5.4 |
| target layer 2 (sliding) | 15 | 373.1 | 4.7 | 18 | 583.2 | 5.6 |
| target layer 3 (sliding) | 15 | 354.1 | 4.6 | 18 | 567.5 | 5.5 |
| target layer 4 (sliding, last: no fused FFN boundary) | 14 | 323.3 | 5.2 | 17 | 537.2 | 5.8 |
| target epilogue in graph (last layer's unfused post-FFN norm + residual, final norm, aux pack, LM head, scale, softcap) | 14 | 1206.6 | 11.5 | 14 | 1243.8 | 12.7 |
| eager ops overlapping the target graph (stream 41: H2D copies, `assign_req_to_token_pool`) | 4 | 7.0 | 0 | 4 | 7.5 | 0 |
| eager tail after target (argmax, accept, draft-KV materialization, next-step prep) | 37 | 370.3 | 54.1 | 37 | 396.3 | 53.0 |
| **whole step** | **279** | **8043** | **212.8** | **296** | **9300** | **218.5** |
| step period (draft start to next draft start) | | **8081** | | | **9359** | |

Graph replays by graphId (measured): at 1 request, 149 target and 149 draft replays, all bs1. At 4 requests, 92 bs4
target replays (graphId 824) plus 7 each at bs3 and bs1 (turn edges), which are excluded.

Segment timeline of the representative step (measured; full kernel lists in Appendix A and B):

| segment | 1 req start..end us | wall | ops | 4 req start..end us | wall | ops |
|---|---|---|---|---|---|---|
| draft graph | 0..4709 | 4709 | 132 | 0..4831 | 4831 | 134 |
| eager (verify prep) | 4712..4752 | 40 | 10 | 4835..4877 | 42 | 10 |
| GPU idle before target graph launch | 4752..4767 | 14.5 | | 4877..4892 | 15.5 | |
| target prologue (interleaved with 3 stream-41 eager ops) | 4767..4801 | 34 | 9 | 4892..4923 | 31 | 9 |
| target layer 0 | 4802..5108 | 306 | 15 | 4923..5500 | 577 | 18 |
| target layer 1 (full) | 5108..5484 | 376 | 15 | 5501..6074 | 573 | 18 |
| target layer 2 | 5485..5806 | 322 | 15 | 6075..6610 | 535 | 18 |
| target layer 3 | 5807..6120 | 313 | 15 | 6610..7164 | 554 | 18 |
| target layer 4 | 6120..6403 | 283 | 14 | 7165..7624 | 459 | 17 |
| target epilogue (LM head 1163 / 1184 us) | 6403..7620 | 1217 | 14 | 7624..8878 | 1254 | 14 |
| eager tail | 7623..8032 | 409 | 37 | 8881..9319 | 438 | 37 |

## 4. Per target layer

### 4.1 Critical-path decomposition per layer (main stream, measured medians)

"small kernels" = the main-stream kernels that are not weight GEMMs, experts or attention: aux cast, two split-K
reduces, two norm-residual boundaries and the pre-expert RMSNorm. "router stall" = the same-stream gap before the
pre-expert RMSNorm beyond the usual 0.45 us; that is the main stream waiting for the router branch on the side stream.

| load | layer | critical path us | weight GEMMs (QKV, o, pooler, unpooler) | experts | attention | small kernels (launches) | router stall | other gaps | launches main + side |
|---|---|---|---|---|---|---|---|---|---|
| 1 req | 0 sliding | 321 | 77.8 | 202.3 | 5.9 | 20.8 (6) | 9.6 | 4.8 | 12 + 3 |
| 1 req | 1 full | 348 | 76.9 | 220.7 | 15.2 | 21.1 (6) | 9.8 | 4.3 | 12 + 3 |
| 1 req | 2 sliding | 346 | 76.7 | 228.1 | 6.1 | 21.0 (6) | 10.0 | 4.2 | 12 + 3 |
| 1 req | 3 sliding | 328 | 76.8 | 210.7 | 6.1 | 20.6 (6) | 9.9 | 4.2 | 12 + 3 |
| 1 req | 4 sliding, last | 298 | 76.9 | 184.4 | 6.2 | 16.6 (5) | 9.2 | 4.3 | 11 + 3 |
| 4 req | 0 sliding | 550 | 80.2 | 419.0 | 11.5 | 20.7 (6) | 14.0 | 4.5 | 12 + 6 |
| 4 req | 1 full | 574 | 79.5 | 423.6 | 32.1 | 20.8 (6) | 14.0 | 4.2 | 12 + 6 |
| 4 req | 2 sliding | 559 | 78.9 | 429.3 | 11.6 | 20.8 (6) | 13.9 | 4.2 | 12 + 6 |
| 4 req | 3 sliding | 543 | 78.9 | 414.5 | 11.5 | 20.4 (6) | 13.8 | 4.0 | 12 + 6 |
| 4 req | 4 sliding, last | 513 | 79.4 | 387.4 | 11.6 | 16.1 (5) | 14.3 | 4.0 | 11 + 6 |

Per typical layer, about **36 us at 1 request and about 39 us at 4 requests** of the critical path is small kernels,
the router stall and gaps, against about 77-80 us of weight GEMMs and 6-32 us of attention. Expert time varies by
layer because dummy-weight routing differs per layer (p10-p90 of the experts kernel is about +-10%).

### 4.2 Kernel sequences (measured; role / call site inferred from `snap-K/python/sglang`)

Layers 0 and 3 have the same kernel sequence as layer 2. Layer 4 is the same minus its last kernel: it has no fused
FFN boundary, so its post-FFN norm and residual run unfused in the epilogue. Positions are in start order;
side-stream kernels (router branch) interleave by start time. Every table below holds 100% of the steady steps
(125/125 and 79/79 share the sequence). Stream 13 is the main stream; 560 / 554 is the router side stream. Reading
notes:
- The large "same-stream gap" of the first side-stream kernel (about 300 / 520 us) is measured from the previous
  layer's side-stream kernel. It is not a stall: ignore it.
- The stall that matters is the same-stream gap of the pre-expert RMSNorm.
- "Sum of median durations" double-counts the overlapping side stream; the critical path is in 4.1.

Layers 0, 3 and 4 at both loads are in `tables.md`.


#### 1 request (verify batch 8 tokens): target layer 2 (sliding)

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


#### 1 request (verify batch 8 tokens): target layer 1 (full attention)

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


#### 4 requests (verify batch 32 tokens): target layer 2 (sliding)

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


#### 4 requests (verify batch 32 tokens): target layer 1 (full attention)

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


## 5. The draft part and everything after the last target layer (measured; roles inferred)

**Draft graph** (132 / 134 launches, 4633 / 4778 us of kernels, 79 / 80 us idle). Per drafter layer there are 22
kernels: fused add + RMSNorm (CuTe) -> conv `kernel_projection` GEMM + split-K reduce + compiled conv (`_grouped_conv`,
`dflash.py:525`) -> QKV GEMM + reduce -> `_table_qk_norm_rope_kernel` -> `store_kvcache_kernel` -> elementwise -> FA4
attention (`ForwardSm90` + `Combine`) -> o_proj GEMM -> conv finish -> add + RMSNorm -> conv prepare GEMM + reduce + conv
-> gate_up GEMM (340 us here) -> `act_and_mul` -> down GEMM + reduce -> conv finish. Then come the draft head (LM head
1157 us here) and the DFlash2 candidate selector: flashinfer `RadixTopKKernel` (58 us),
`StableSortTopKByValueKernel`, 6 scalar elementwise ops, two rank-256 selector GEMMs + reduce, 3 Triton fused ops,
RNG, `_selector_walk_kernel` and 3 small device-to-device copies. 95 / 96 of the 132 / 134 draft kernels are under
5 us: 191 / 225 us of kernels plus about 54 us of gaps per step. That cost would not shrink with the drafter's 8x
size.

**After the last target layer**:
- **In graph, epilogue, 14 launches.** The last layer's unfused post-FFN norm and gated residual (`muse_spark.py:1293`)
  is 8 torch kernels (one of them a 6.1 us RMSNorm), about 20-21.5 us. Then the final norm (`vectorized_layer_norm_kernel` on fp32, 10.7 / 10.2 us),
  `CatArrayBatchedCopy` (aux hidden pack, 2.2 / 3.1 us), a memset, the LM head GEMM (1165 / 1184 us, 8x a real rank's),
  the logit scale (4.2 / 13.3 us) and `softcap_inplace_logits_kernel` (3.2 / 10.9 us). At 4 requests the scale and the
  softcap each make a full pass over the [32, 202048] fp32 logits.
- **Eager tail, 37 launches, about 410 / 440 us wall, 54 / 53 us GPU idle.**
  - Target argmax: `reduce_kernel` 10.3 / 18.1 us, the third pass over the logits.
  - `_dflash_accept_bonus_contig_kernel` (`kernels/ops/speculative/dflash.py`) and 7 scalar bookkeeping kernels
    (1x1x1 grids).
  - Draft-KV materialization (`fused_kv_materialize.py`; 8x a real rank's): context projection GEMM 233 / 247 us +
    reduce, a CuTe op, the K/V projection GEMM for all 5 drafter layers 58.5 / 60.8 us + reduce,
    `_fused_norm_rope_kernel_stacked`, then `set_kv_buffer_prefix_valid_tiled` **5 times** (one launch per drafter layer).
  - Next-step prep: index ops, `_prepare_dflash_draft_block_contig_kernel`, 2 device-to-host copies (scheduler sync),
    embedding gather, RMSNorm, `_small_copy_kernel`, copies, `_fused_decode_metadata_kernel`.
- **Eager verify prep between the draft and target graphs**: 9 launches (`_small_copy_kernel`, index ops,
  `_fused_decode_metadata_kernel`, 3 copies of 256 B). 13-15 us of kernels and 24-25 us of gaps, then about 15-18 us of
  GPU idle before the target graph's first kernel (graph launch).

## 6. Ranked chains of small kernels (each under ~5 us of work)

### 6.1 Inside each target layer (per layer; wall = kernels + same-stream gaps on the critical path; measured)

| rank | chain (main stream, in order) | launches | wall per layer, 1 req | wall per layer, 4 req | what it computes | what one fused kernel would have to do |
|---|---|---|---|---|---|---|
| 1 | pooler split-K reduce -> **wait for router branch** -> pre-expert RMSNorm (`F.rms_norm`, `muse_spark_layers.py:117` via `muse_spark_fp4_moe.py:604`) -> experts. Side stream: 1 req: TF32 cuBLAS GEMM (split-K 52) + reduce + `routing_kernel`; 4 req: bf16 hi GEMM + reduce + lo GEMM + reduce + add + `routing_kernel` | 2 main + 3 side (1 req) / 2 + 6 (4 req) | **18.7** (2.05 + 10.4 stall + 6.2) | **22.7** (2.2 + 14.4 stall + 6.1) | 32 fp32 router logits per token from the normalized FFN input (1 MB fp32 / 2x0.5 MB bf16 weights), sigmoid + bias + top-8 + renorm + scale; RMSNorm (with weight) of the 4096-wide pooler output | Compute the 32 logits + top-8 routing from the row the attn-boundary kernel already holds (it already writes the fp32 router input), so no side stream is needed. Apply the pre-expert RMSNorm in the experts kernel's activation staging, or in the pooler's split-K reduce epilogue (the reduce has the whole 4096-wide row). The side branch does not overlap today (measured: the router GEMM starts with the pooler GEMM but ends 5-6 us after it, then the reduce + routing follow). Likely cause (inferred): the pooler GEMM's 128 CTAs (grid 2x64, 384 threads) fill 128 of 132 SMs, so the router CTAs mostly queue behind it; their 30-32 us "durations" are mostly waiting. |
| 2 | FFN boundary (`muse_spark_norm_residual_kernel`, `muse_spark.py:1296`) -> aux fp32->bf16 cast (`muse_spark.py:1489`) -> [QKV GEMM] -> QKV split-K reduce | 3 | 8.5 (4.2 + 1.3 + 2.0 + ~1 gaps) | 9.5 (4.8 + 1.5 + 2.2 + ~1) | post-FFN norm + gated residual + next input norm; bf16 copy of the residual stream for DFlash; sum of cuBLAS split-K partials of the [2304 x 8192] GEMM | Boundary kernel also writes the bf16 aux copy (capture layers only) -> -1 launch. A QKV GEMM without split-K, or the verify attention kernel summing the split-K partials as it loads q/k/v/gate -> -1 launch. Larger step: boundary as the unpooler GEMM epilogue, which needs the full 8192-wide row for the RMS across N-tiles (grid 2x64): cluster/DSMEM reduction. |
| 3 | o_proj -> attn boundary (`muse_spark_norm_residual_kernel`, `muse_spark.py:1273`) -> pooler | 1 | 5.4 (5.2 + 0.2) | 4.3 (4.1 + 0.2) | post-attn norm + gated residual + pre-FFN norm (+ fp32 router input at <= 8 tokens) | As an o_proj epilogue it needs a cross-CTA row reduction (o_proj N is split over 128 CTAs). Otherwise keep it and absorb chain 1's router into it. |
| - | the 11 other inter-kernel gaps of the layer | - | about 4.3 | about 4.2 | graph-replay gap of 0.4-0.6 us per main-stream kernel | fewer launches |

Per layer, the three chains plus gaps come to about **37 us at 1 request (12 main + 3 side launches) and 41 us at 4
requests (12 + 6 launches)**. Of that, the router stall alone is 10-14 us.

### 6.2 Once per step (outside the layers; measured)

| rank | chain | where | launches | wall us 1 req / 4 req | kernel us 1 / 4 | what it computes | fused kernel would |
|---|---|---|---|---|---|---|---|
| 1 | drafter per-layer small chains x 5 layers: split-K reduce + table QK-norm-RoPE + `store_kvcache` + elementwise (4 launches, about 10 us); down split-K reduce + conv finish + add-RMSNorm (3, about 8.6 us); conv finish + norm (2, about 5.5 us); 2x reduce + conv prepare (2, about 4.3 us each) | draft graph | about 13 per layer, about 65 total | about 33 per layer, about 165 total | about 26 per layer | glue around the drafter GEMMs | fold reduces into GEMM epilogues (or no split-K), conv prepare/finish into the norm kernels, KV store into the QK-norm-RoPE kernel |
| 2 | DFlash2 selector tail after the draft LM head (`StableSortTopK` ... `_selector_walk_kernel`, 3 device-to-device copies) | draft graph | 18 / 19 (+ `RadixTopK` 58 us before it) | 43.0 / 49.4 | 35.0 / 40.9 | candidate top-k sort, rank-256 selector projections, lattice walk, sampling RNG, output copies | one selector kernel after the top-k |
| 3 | draft-KV write + next-step prep: reduce, CuTe op, `_fused_norm_rope_kernel_stacked`, 5x `set_kv_buffer_prefix_valid_tiled`, 2 index, `_prepare_dflash_draft_block_contig_kernel`, device-to-host copy, embedding gather | eager tail | 11 | 36.3 / 36.6 | 22.5 / 22.2 | K-norm + RoPE for 5 drafter layers, 5 KV writes, next draft block | 1 launch writing all 5 layers' KV; block prep in the same kernel |
| 4 | verify prep: `_small_copy_kernel`, index, elementwise, 3 copies, `_fused_decode_metadata_kernel` | eager, between graphs | 9 (+ about 15-18 us idle until the graph starts) | 37.4 / 39.5 | 13.3 / 14.5 | verify inputs, positions, FA metadata | move into the target graph, or one metadata kernel |
| 5 | accept + bookkeeping: `_dflash_accept_bonus_contig_kernel` + 7 scalar 1x1x1 ops | eager tail | 8 | 32.4 / 31.7 | 11.1 / 10.9 | accept length, bonus token, seq-len / position updates | one accept kernel (gaps of 2.1-2.9 us each: CPU launch-bound) |
| 6 | target prologue: fp32 cast + 6-op torch RMSNorm of layer 0's input (after embedding gather + embed norm) | target graph | 7 | 20.1 / 21.3 | 17.2 / 19.1 | `stream.to(fp32)`, `self_attn_input_norm` | one embed + norm + norm kernel |
| 7 | next-step metadata (pos 29-36 of the tail) | eager tail | 8 | 20.0 / 20.3 | 11.1 / 11.5 | seq lens, page-table copy, decode metadata | one kernel |
| 8 | last layer's unfused post-FFN norm + gated residual (`muse_spark.py:1293`, torch ops) | target epilogue | 8 (incl. a 6.1 us RMSNorm; the sub-5-us run is 6 launches, 13.7 / 14.7 us) | 23.7 / 24.9 | 20.3 / 21.5 | as the FFN boundary, without the next norm | the boundary kernel with the final norm as the "next" norm (removes the 10.7 us fp32 final norm too) |
| 9 | logit scale + softcap (+ the argmax in the tail) | epilogue + tail | 2 (+1) | 8.1 / 24.7 (+10.3 / 18.1) | 7.4 / 24.2 | 3 passes over the [8 or 32, 202048] fp32 logits | LM head GEMM epilogue doing scale + softcap (+ per-tile argmax) |

## 7. Kernels whose time is not set by their work (measured durations; floors inferred)

Floor = weight (or KV) bytes / 3.0 TB/s. "x floor" = measured / floor.

| kernel | bytes streamed | floor us | 1 req us (x floor) | 4 req us (x floor) | verdict |
|---|---|---|---|---|---|
| QKV+o-gate GEMM [2304 x 8192] bf16 | 37.7 MB | 12.6 | 15.9 (1.26x); 17.9 with its split-K reduce (1.42x) | 16.6 (1.32x); 18.8 with reduce (1.49x) | near the floor; the reduce is pure overhead |
| o_proj [8192 x 1024] bf16 | 16.8 MB | 5.6 | 8.3 (1.48x) | 8.6 (1.54x) | about 3 us above the floor: short K=1024, fixed ramp/tail |
| pooler [4096 x 8192] bf16 | 67.1 MB | 22.4 | 26.6 (1.19x); 28.6 with reduce | 27.3 (1.22x); 29.5 with reduce | at the floor (a real rank streams 1/8 of it) |
| unpooler [8192 x 4096] bf16 | 67.1 MB | 22.4 | 26.0 (1.16x) | 26.5 (1.18x) | at the floor (1/8 on a real rank) |
| router logits | 1.0 MB fp32 (1 req) / 2 x 0.5 MB bf16 (4 req) | 0.3 | 32.0 TF32 split-K 52 + 4.1 reduce | 29.6 + 2.1 + 4.5 + 1.9 + 1.2 | **not work**: SM starvation behind the pooler + split-K + launch chain; costs 10 / 14 us of critical path |
| routing (`routing_kernel`) | tiny | - | 4.2 | 2.7 | latency |
| pre-expert RMSNorm (torch `vectorized_layer_norm_kernel`, 8 / 32 CTAs) | 64 / 256 KB | <0.1 | 6.2 | 6.1 | **latency/occupancy**: one CTA per row; the JIT norm-residual kernels do more work in 4-5 us |
| norm-residual boundaries (JIT) | 0.3-1 MB | <0.5 | 5.2 and 4.2 | 4.1 and 4.8 | latency |
| split-K reduces (cuBLAS) | <0.2 MB | - | 2.0 each | 2.2 each | launch + latency only |
| aux cast fp32->bf16 | 0.4 MB | 0.1 | 1.3 | 1.5 | launch floor (trivial kernels take 1.0-1.3 us in a graph) |
| verify attention, sliding (`lean8s` / `attn8`) | KV 2048 x 2 heads x 128 B: 0.5 MB / request | 0.2 / 0.7 | 6.1 | 11.6 | latency-bound (fixed cost of the kernel) |
| verify attention, full (`attn8` / `attn8w`), contexts about 9-14k | about 3.1 MB / 12.4 MB | 1.0 / 4.1 | 15.2 (about 15x) | 32.1 (about 8x) | **not bandwidth**: parallelism/latency at these contexts (plans 15x8 / 3x4 clusters) |
| experts `moe_kernel` | 28.3 MB per distinct expert (NVFP4 codes + scales) | 272 for 28.8 experts (uniform routing, 8 tokens) / 302 for all 32 | 202-228 (layer-dependent) | 414-429 (1.37-1.42x of the all-32 floor) | 1 req: streaming at the floor (only possible if about 22-25 distinct experts are hit; dummy-weight routing in a verify block is correlated; not measured). 4 req: **about 120 us above the floor**, not memory-bound; cause unknown (per-expert multi-token compute or multi-pass schedule; needs ncu) |
| target LM head [202048 x 8192] bf16 | 3.31 GB | 1103 | 1165 (1.06x) | 1184 (1.07x) | at the floor (8x a real rank) |
| draft KV materialization GEMMs (8192 x 40960 context fc; 10240 x 8192 stacked K/V) | 671 MB / 168 MB | 224 / 56 | 233 / 58.5 (1.04x) | 247 / 60.8 (1.10x) | at the floor (8x a real rank) |
| drafter gate_up / down / QKV / o_proj / conv proj / draft LM head | 939 / 470 / 168 / 134 / 34 MB / 3.31 GB | 313 / 157 / 56 / 45 / 11 / 1103 | 340 / 163 / 63 / 50 / 14.7 / 1157 | similar | at the floor (1.04-1.13x; conv proj 1.31x) |

## 8. Launch-latency-bound vs work-bound

- **Graph launch cost (measured).** Inside a CUDA-graph replay the gap between consecutive kernels is 0.4-0.6 us, and a
  kernel with no real work still takes 1.0-1.3 us. Each extra launch in a graph therefore costs about 1.5-2 us of wall
  time. Outside graphs (verify prep, eager tail) the CPU-side gaps are 1.1-2.9 us per launch, so an extra launch costs
  about 2.5-4 us.
- **The target layer itself is already tight.** It has 15 launches (18 at 4 requests) and only about 5 us of GPU idle
  per layer.
- **Weight-streaming kernels are work-bound** (within 1.16-1.32x of 3.0 TB/s): QKV, pooler, unpooler, LM head, the
  drafter and draft-KV GEMMs, and the experts kernel at 1 request.
- **Not work-bound on the critical path, per layer** (about 37-41 us of the 300-575 us layer here):
  - the router branch, a 10-14 us stall because cuBLAS TF32/split-bf16 + split-K + a routing kernel run behind a
    pooler GEMM that fills the GPU;
  - the torch pre-expert RMSNorm (6 us);
  - two cuBLAS split-K reduces (2 us each);
  - two norm-residual boundary kernels (4-5 us each);
  - the aux cast (1.3 us);
  - about 4 us of inter-kernel gaps.
- **Other non-work-bound kernels**: o_proj is about 3 us over its floor, full-attention verify runs 8-15x its KV floor
  at these contexts, and at 4 requests the experts kernel is about 1.4x over its floor.
- **Per step, launch-bound overhead concentrates outside the target layers.** The drafter has about 95 sub-5-us
  kernels (about 245 us of wall per step). The eager regions between and after the graphs have 46 CPU-launched
  kernels with about 80 us of GPU idle, plus about 15-18 us of idle before the target graph replay. Those parts do not
  scale with the drafter's or LM head's size.
- **What this means for a real TP8 rank (inferred).** The experts drop to about 1/4 (about 7 distinct experts at 8
  tokens: about 200 MB, about 66 us), the pooler and unpooler to 1/8 (+ an all-gather each), and 2 all-reduces are
  added. The latency-bound items above then become roughly a third to a half of each of the 62 layers at 1 request:
  router branch fully exposed, RMSNorm, reduces, boundaries, gaps, plus the collectives. That makes chain 1 (router +
  pre-expert norm) and chain 2 (boundary + aux + QKV reduce) the per-layer fusion candidates with the largest
  multiplier.


## Appendix A: representative step at 1 request (verify batch 8 tokens), every kernel in order (measured)

Representative step #62 (period 8037.7 us). Columns: index, segment (draft graph / eager / target graph), target layer (pro = prologue, epi = epilogue), start us from the step's first kernel, duration us, gap us to the previous op's end (start order), GPU idle us before it, stream, grid, kernel.

```
   # seg     layer     start     dur    gap   idle stream         grid name
   0 draft               0.0     2.6    0.0    0.0     13        8x1x1 memalign128oi64819281921_tensorptrbf16gmemalign16o81921_tensorptrbf16gmemalign128oi64819281921___T_0
   1 draft               3.2    14.6    0.6    0.6     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT
   2 draft              18.4     1.6    0.6    0.6     13       64x1x1 cublasLt::splitKreduce_kernel
   3 draft              20.5     1.6    0.4    0.4     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
   4 draft              22.6    62.6    0.5    0.5     13       4x20x1 nvjet_sm90_tst_256x8_64x6_4x1_v_bz_splitK_TNT
   5 draft              85.8     2.0    0.6    0.6     13      320x1x1 cublasLt::splitKreduce_kernel
   6 draft              88.1     2.0    0.4    0.4     13       8x72x1 _table_qk_norm_rope_kernel
   7 draft              91.0     1.3    0.9    0.9     13       32x1x1 sglang::store_kvcache_kernel
   8 draft              92.9     2.5    0.6    0.6     13      128x1x1 at::native::elementwise_kernel
   9 draft              95.9    13.8    0.5    0.5     13       8x16x1 ForwardSm90_object_at__tensor000o811121081_tensorptrbf16gmemalign16oi64div81i64div8i64div8_tensorp_0
  10 draft             110.9     2.9    1.1    1.1     13       64x1x1 ionForwardCombine_object_at__tensorptrf32gmemalign16o128i64div41i64div4i64div4_tensorptrf32gmemo1i_0
  11 draft             114.2    49.2    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT
  12 draft             163.7     1.5    0.3    0.3     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  13 draft             165.9     2.9    0.7    0.7     13        8x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
  14 draft             169.2    14.1    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT
  15 draft             184.6     1.7    1.3    1.3     13       64x1x1 cublasLt::splitKreduce_kernel
  16 draft             186.8     1.4    0.4    0.4     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  17 draft             188.7   339.8    0.5    0.5     13       2x66x1 nvjet_sm90_tst_256x8_64x6_2x1_v_bz_TNT
  18 draft             529.1     1.9    0.7    0.7     13      112x1x1 sglang::act_and_mul_kernel
  19 draft             531.5   162.7    0.4    0.4     13       2x64x1 nvjet_sm90_tst_128x8_64x12_2x1_v_bz_splitK_TNT
  20 draft             694.8     2.5    0.6    0.6     13      256x1x1 cublasLt::splitKreduce_kernel
  21 draft             697.7     1.5    0.4    0.4     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  22 draft             699.9     2.8    0.7    0.7     13        8x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
  23 draft             703.4    14.1    0.7    0.7     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT
  24 draft             718.1     1.6    0.6    0.6     13       64x1x1 cublasLt::splitKreduce_kernel
  25 draft             720.2     1.4    0.4    0.4     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  26 draft             722.0    61.5    0.5    0.5     13       4x20x1 nvjet_sm90_tst_256x8_64x6_4x1_v_bz_splitK_TNT
  27 draft             784.1     2.0    0.6    0.6     13      320x1x1 cublasLt::splitKreduce_kernel
  28 draft             786.5     2.0    0.4    0.4     13       8x72x1 _table_qk_norm_rope_kernel
  29 draft             789.2     1.3    0.6    0.6     13       32x1x1 sglang::store_kvcache_kernel
  30 draft             791.0     2.5    0.4    0.4     13      128x1x1 at::native::elementwise_kernel
  31 draft             793.9    13.7    0.5    0.5     13       8x16x1 ForwardSm90_object_at__tensor000o811121081_tensorptrbf16gmemalign16oi64div81i64div8i64div8_tensorp_0
  32 draft             808.7     2.9    1.0    1.0     13       64x1x1 ionForwardCombine_object_at__tensorptrf32gmemalign16o128i64div41i64div4i64div4_tensorptrf32gmemo1i_0
  33 draft             812.1    49.6    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT
  34 draft             862.0     1.6    0.3    0.3     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  35 draft             864.2     3.0    0.6    0.6     13        8x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
  36 draft             867.8    13.9    0.5    0.5     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT
  37 draft             882.3     1.7    0.6    0.6     13       64x1x1 cublasLt::splitKreduce_kernel
  38 draft             884.4     1.9    0.4    0.4     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  39 draft             886.8   325.3    0.4    0.4     13       2x66x1 nvjet_sm90_tst_256x8_64x6_2x1_v_bz_TNT
  40 draft            1212.7     1.9    0.6    0.6     13      112x1x1 sglang::act_and_mul_kernel
  41 draft            1215.1   161.3    0.5    0.5     13       2x64x1 nvjet_sm90_tst_128x8_64x12_2x1_v_bz_splitK_TNT
  42 draft            1377.1     2.5    0.6    0.6     13      256x1x1 cublasLt::splitKreduce_kernel
  43 draft            1380.1     1.6    0.4    0.4     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  44 draft            1382.3     3.0    0.6    0.6     13        8x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
  45 draft            1386.5    14.3    1.2    1.2     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT
  46 draft            1401.4     1.7    0.7    0.7     13       64x1x1 cublasLt::splitKreduce_kernel
  47 draft            1403.5     1.5    0.4    0.4     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  48 draft            1405.5    62.1    0.4    0.4     13       4x20x1 nvjet_sm90_tst_256x8_64x6_4x1_v_bz_splitK_TNT
  49 draft            1468.2     2.1    0.6    0.6     13      320x1x1 cublasLt::splitKreduce_kernel
  50 draft            1470.7     2.2    0.4    0.4     13       8x72x1 _table_qk_norm_rope_kernel
  51 draft            1473.8     1.4    0.8    0.8     13       32x1x1 sglang::store_kvcache_kernel
  52 draft            1475.9     2.5    0.7    0.7     13      128x1x1 at::native::elementwise_kernel
  53 draft            1478.9    14.3    0.5    0.5     13       8x16x1 ForwardSm90_object_at__tensor000o811121081_tensorptrbf16gmemalign16oi64div81i64div8i64div8_tensorp_0
  54 draft            1494.3     2.8    1.1    1.1     13       64x1x1 ionForwardCombine_object_at__tensorptrf32gmemalign16o128i64div41i64div4i64div4_tensorptrf32gmemo1i_0
  55 draft            1497.6    49.2    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT
  56 draft            1547.1     1.5    0.3    0.3     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  57 draft            1549.2     2.9    0.6    0.6     13        8x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
  58 draft            1552.5    14.0    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT
  59 draft            1567.1     1.7    0.6    0.6     13       64x1x1 cublasLt::splitKreduce_kernel
  60 draft            1569.4     1.4    0.6    0.6     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  61 draft            1571.3   328.1    0.5    0.5     13       2x66x1 nvjet_sm90_tst_256x8_64x6_2x1_v_bz_TNT
  62 draft            1900.0     2.0    0.6    0.6     13      112x1x1 sglang::act_and_mul_kernel
  63 draft            1902.5   161.8    0.5    0.5     13       2x64x1 nvjet_sm90_tst_128x8_64x12_2x1_v_bz_splitK_TNT
  64 draft            2064.9     2.6    0.6    0.6     13      256x1x1 cublasLt::splitKreduce_kernel
  65 draft            2068.1     1.5    0.6    0.6     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  66 draft            2070.4     2.9    0.9    0.9     13        8x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
  67 draft            2073.8    15.0    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT
  68 draft            2089.7     1.7    0.9    0.9     13       64x1x1 cublasLt::splitKreduce_kernel
  69 draft            2091.8     1.5    0.5    0.5     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  70 draft            2093.8    62.1    0.4    0.4     13       4x20x1 nvjet_sm90_tst_256x8_64x6_4x1_v_bz_splitK_TNT
  71 draft            2156.6     2.0    0.7    0.7     13      320x1x1 cublasLt::splitKreduce_kernel
  72 draft            2159.1     2.2    0.4    0.4     13       8x72x1 _table_qk_norm_rope_kernel
  73 draft            2162.2     1.4    1.0    1.0     13       32x1x1 sglang::store_kvcache_kernel
  74 draft            2164.1     2.6    0.5    0.5     13      128x1x1 at::native::elementwise_kernel
  75 draft            2167.1    13.4    0.4    0.4     13       8x16x1 ForwardSm90_object_at__tensor000o811121081_tensorptrbf16gmemalign16oi64div81i64div8i64div8_tensorp_0
  76 draft            2181.4     2.8    0.9    0.9     13       64x1x1 ionForwardCombine_object_at__tensorptrf32gmemalign16o128i64div41i64div4i64div4_tensorptrf32gmemo1i_0
  77 draft            2184.7    49.9    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT
  78 draft            2234.9     1.5    0.3    0.3     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  79 draft            2237.1     2.8    0.6    0.6     13        8x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
  80 draft            2240.4    14.0    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT
  81 draft            2255.0     1.7    0.6    0.6     13       64x1x1 cublasLt::splitKreduce_kernel
  82 draft            2257.2     1.4    0.4    0.4     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  83 draft            2259.0   325.0    0.4    0.4     13       2x66x1 nvjet_sm90_tst_256x8_64x6_2x1_v_bz_TNT
  84 draft            2584.6     2.0    0.6    0.6     13      112x1x1 sglang::act_and_mul_kernel
  85 draft            2587.1   161.4    0.4    0.4     13       2x64x1 nvjet_sm90_tst_128x8_64x12_2x1_v_bz_splitK_TNT
  86 draft            2749.2     2.6    0.7    0.7     13      256x1x1 cublasLt::splitKreduce_kernel
  87 draft            2752.2     1.5    0.4    0.4     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  88 draft            2754.4     2.9    0.7    0.7     13        8x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
  89 draft            2757.8    14.1    0.5    0.5     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT
  90 draft            2772.6     1.7    0.7    0.7     13       64x1x1 cublasLt::splitKreduce_kernel
  91 draft            2774.7     1.5    0.5    0.5     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  92 draft            2776.7    62.8    0.5    0.5     13       4x20x1 nvjet_sm90_tst_256x8_64x6_4x1_v_bz_splitK_TNT
  93 draft            2840.2     2.1    0.7    0.7     13      320x1x1 cublasLt::splitKreduce_kernel
  94 draft            2842.8     2.1    0.4    0.4     13       8x72x1 _table_qk_norm_rope_kernel
  95 draft            2845.6     1.4    0.7    0.7     13       32x1x1 sglang::store_kvcache_kernel
  96 draft            2847.4     2.5    0.4    0.4     13      128x1x1 at::native::elementwise_kernel
  97 draft            2850.4    13.2    0.4    0.4     13       8x16x1 ForwardSm90_object_at__tensor000o811121081_tensorptrbf16gmemalign16oi64div81i64div8i64div8_tensorp_0
  98 draft            2864.5     2.9    1.0    1.0     13       64x1x1 ionForwardCombine_object_at__tensorptrf32gmemalign16o128i64div41i64div4i64div4_tensorptrf32gmemo1i_0
  99 draft            2867.8    50.0    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT
 100 draft            2918.2     1.5    0.3    0.3     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
 101 draft            2920.4     2.9    0.8    0.8     13        8x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
 102 draft            2923.8    13.9    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT
 103 draft            2938.4     1.7    0.8    0.8     13       64x1x1 cublasLt::splitKreduce_kernel
 104 draft            2940.6     1.5    0.4    0.4     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
 105 draft            2942.5   324.8    0.4    0.4     13       2x66x1 nvjet_sm90_tst_256x8_64x6_2x1_v_bz_TNT
 106 draft            3268.0     2.0    0.6    0.6     13      112x1x1 sglang::act_and_mul_kernel
 107 draft            3270.4   162.6    0.4    0.4     13       2x64x1 nvjet_sm90_tst_128x8_64x12_2x1_v_bz_splitK_TNT
 108 draft            3433.5     2.5    0.6    0.6     13      256x1x1 cublasLt::splitKreduce_kernel
 109 draft            3436.5     1.5    0.4    0.4     13       64x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
 110 draft            3438.2     3.1    0.2    0.2     13        8x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
 111 draft            3444.0     0.8    2.7    2.7     13              [memset 4B]
 112 draft            3450.4  1156.7    5.6    5.6     13       2x66x1 nvjet_sm90_tst_512x8_64x3_2x1_v_bz_TNT
 113 draft            4607.3    58.1    0.2    0.2     13       14x1x1 flashinfer::sampling::RadixTopKKernel_Unified
 114 draft            4665.9     3.0    0.4    0.4     13        7x1x1 flashinfer::sampling::StableSortTopKByValueKernel
 115 draft            4669.3     1.5    0.4    0.4     13        1x1x1 at::native::unrolled_elementwise_kernel
 116 draft            4671.2     1.5    0.4    0.4     13        1x1x1 at::native::unrolled_elementwise_kernel
 117 draft            4673.1     1.2    0.4    0.4     13        1x1x1 at::native::vectorized_elementwise_kernel
 118 draft            4674.9     1.2    0.5    0.5     13        1x1x1 at::native::vectorized_elementwise_kernel
 119 draft            4676.5     1.4    0.4    0.4     13        1x1x1 at::native::vectorized_elementwise_kernel
 120 draft            4678.3     1.2    0.4    0.4     13        1x1x1 at::native::vectorized_elementwise_kernel
 121 draft            4680.1     4.8    0.6    0.6     13        4x6x1 nvjet_sm90_tst_64x8_64x16_4x1_v_bz_splitK_TNT
 122 draft            4685.6     2.0    0.7    0.7     13        8x1x1 cublasLt::splitKreduce_kernel
 123 draft            4688.0     1.8    0.4    0.4     13      224x1x1 triton_poi_fused_cat_expand_index_mul_slice_unsqueeze_0
 124 draft            4690.2     1.6    0.4    0.4     13      224x1x1 triton_poi_fused_index_1
 125 draft            4692.3     2.6    0.5    0.5     13        2x7x1 nvjet_sm90_tst_64x8_64x16_1x2_h_bz_TNT
 126 draft            4695.5     1.1    0.6    0.6     13       14x1x1 triton_poi_fused_add_permute_unsqueeze_view_2
 127 draft            4697.0     2.0    0.4    0.4     13        1x1x1 at::native::anon::distribution_elementwise_grid_stride_kernel
 128 draft            4699.5     4.9    0.5    0.5     13        1x1x1 _selector_walk_kernel
 129 draft            4704.8     1.0    0.4    0.4     13              [memcpy DtoD 56B]
 130 draft            4706.2     1.0    0.4    0.4     13              [memcpy DtoD 896B]
 131 draft            4707.7     1.2    0.5    0.5     13              [memcpy DtoD 448B]
 132 eager            4712.4     1.3    3.5    3.5     13              [memcpy DtoD 8B]
 133 eager            4716.0     1.3    2.2    2.2     13              [memcpy DtoD 56B]
 134 eager            4719.7     1.6    2.5    2.5     13        5x1x1 _small_copy_kernel
 135 eager            4723.6     2.2    2.3    2.3     13        1x1x1 at::native::index_elementwise_kernel
 136 eager            4728.6     1.1    2.8    2.8     13        1x1x1 at::native::vectorized_elementwise_kernel
 137 eager            4732.6     1.1    2.9    2.9     13              [memcpy DtoD 64B]
 138 eager            4736.6     2.8    2.8    2.8     13     1x1024x1 _fused_decode_metadata_kernel
 139 eager            4741.7     1.1    2.3    2.3     13              [memcpy DtoD 64B]
 140 eager            4745.5     1.1    2.8    2.8     13              [memcpy DtoD 64B]
 141 eager            4749.7     2.6    3.1    3.1     41              [memcpy HtoD 4B]
 142 target  pro      4766.8     6.3   14.5   14.5     13       64x1x1 at::native::anon::indexSelectSmallIndex
 143 target  pro      4772.5     8.6   -0.5    0.0     13        8x1x1 at::native::anon::vectorized_layer_norm_kernel
 144 eager            4773.1     1.4   -8.1    0.0     41              [memcpy HtoD 4B]
 145 eager            4777.2     2.4    2.8    0.0     41        1x1x1 at::native::index_elementwise_kernel
 146 target  pro      4781.6     3.2    2.0    0.4     13      128x1x1 at::native::unrolled_elementwise_kernel
 147 eager            4782.7     1.8   -2.1    0.0     41        1x1x1 assign_req_to_token_pool
 148 target  pro      4785.2     1.3    0.7    0.4     13       64x1x1 at::native::vectorized_elementwise_kernel
 149 target  pro      4787.0     3.2    0.4    0.4     13        8x1x1 at::native::reduce_kernel
 150 target  pro      4790.9     1.2    0.8    0.8     13        1x1x1 at::native::vectorized_elementwise_kernel
 151 target  pro      4792.5     1.2    0.4    0.4     13        1x1x1 at::native::vectorized_elementwise_kernel
 152 target  pro      4794.3     2.0    0.5    0.5     13      256x1x1 at::native::elementwise_kernel
 153 target  pro      4796.7     4.4    0.4    0.4     13      128x1x1 at::native::elementwise_kernel
 154 target  0        4801.6     1.2    0.5    0.5     13       64x1x1 at::native::vectorized_elementwise_kernel
 155 target  0        4803.5    16.6    0.7    0.7     13       4x18x1 nvjet_sm90_tst_64x8_64x16_4x1_v_bz_splitK_TNT
 156 target  0        4820.8     1.9    0.6    0.6     13       72x1x1 cublasLt::splitKreduce_kernel
 157 target  0        4823.1     5.7    0.4    0.4     13       16x4x1 sglang::anon::lean8s_kernel
 158 target  0        4829.3     8.4    0.5    0.5     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT
 159 target  0        4837.9     5.2    0.2    0.2     13        8x1x1 sglang::muse_spark_norm_residual_kernel
 160 target  0        4843.6    26.5    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT
 161 target  0        4843.9    32.2  -26.3    0.0    560       1x1x52 cutlass::Kernel2
 162 target  0        4870.3     2.1   -5.8    0.0     13      128x1x1 cublasLt::splitKreduce_kernel
 163 target  0        4876.3     3.4    3.9    0.3    560        1x1x1 cublasLt::splitKreduce_kernel
 164 target  0        4877.8     4.0   -1.9    0.0    560        8x1x1 sglang::muse_spark::routing_kernel
 165 target  0        4882.3     6.2    0.4    0.4     13        8x1x1 at::native::anon::vectorized_layer_norm_kernel
 166 target  0        4888.9   186.7    0.4    0.4     13      132x1x1 sglang::anon::moe_kernel
 167 target  0        5076.4    27.2    0.8    0.8     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT
 168 target  0        5103.5     4.4   -0.2    0.0     13        8x1x1 sglang::muse_spark_norm_residual_kernel
 169 target  1        5108.3     1.3    0.4    0.4     13       64x1x1 at::native::vectorized_elementwise_kernel
 170 target  1        5110.1    15.8    0.4    0.4     13       4x18x1 nvjet_sm90_tst_64x8_64x16_4x1_v_bz_splitK_TNT
 171 target  1        5126.0     2.0    0.1    0.1     13       72x1x1 cublasLt::splitKreduce_kernel
 172 target  1        5128.5    15.4    0.5    0.5     13       8x15x1 sglang::anon::attn8_kernel
 173 target  1        5144.4     8.4    0.6    0.6     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT
 174 target  1        5153.0     5.3    0.2    0.2     13        8x1x1 sglang::muse_spark_norm_residual_kernel
 175 target  1        5158.7    27.0    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT
 176 target  1        5158.9    33.1  -26.8    0.0    560       1x1x52 cutlass::Kernel2
 177 target  1        5185.7     2.2   -6.2    0.0     13      128x1x1 cublasLt::splitKreduce_kernel
 178 target  1        5192.2     3.8    4.3    0.3    560        1x1x1 cublasLt::splitKreduce_kernel
 179 target  1        5193.9     4.1   -2.1    0.0    560        8x1x1 sglang::muse_spark::routing_kernel
 180 target  1        5198.4     6.2    0.4    0.4     13        8x1x1 at::native::anon::vectorized_layer_norm_kernel
 181 target  1        5205.0   247.8    0.4    0.4     13      132x1x1 sglang::anon::moe_kernel
 182 target  1        5453.7    25.9    0.9    0.9     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT
 183 target  1        5479.7     4.2    0.1    0.1     13        8x1x1 sglang::muse_spark_norm_residual_kernel
 184 target  2        5484.5     1.3    0.5    0.5     13       64x1x1 at::native::vectorized_elementwise_kernel
 185 target  2        5486.2    16.4    0.4    0.4     13       4x18x1 nvjet_sm90_tst_64x8_64x16_4x1_v_bz_splitK_TNT
 186 target  2        5502.7     2.0    0.1    0.1     13       72x1x1 cublasLt::splitKreduce_kernel
 187 target  2        5505.2     6.0    0.5    0.5     13       16x4x1 sglang::anon::lean8s_kernel
 188 target  2        5511.7     8.5    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT
 189 target  2        5520.4     5.2    0.2    0.2     13        8x1x1 sglang::muse_spark_norm_residual_kernel
 190 target  2        5526.0    26.6    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT
 191 target  2        5526.2    31.9  -26.4    0.0    560       1x1x52 cutlass::Kernel2
 192 target  2        5552.6     2.0   -5.5    0.0     13      128x1x1 cublasLt::splitKreduce_kernel
 193 target  2        5558.4     4.0    3.9    0.3    560        1x1x1 cublasLt::splitKreduce_kernel
 194 target  2        5560.4     4.2   -2.1    0.0    560        8x1x1 sglang::muse_spark::routing_kernel
 195 target  2        5564.9     6.1    0.4    0.4     13        8x1x1 at::native::anon::vectorized_layer_norm_kernel
 196 target  2        5571.5   202.2    0.4    0.4     13      132x1x1 sglang::anon::moe_kernel
 197 target  2        5774.7    27.0    0.9    0.9     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT
 198 target  2        5801.7     4.5    0.1    0.1     13        8x1x1 sglang::muse_spark_norm_residual_kernel
 199 target  3        5806.6     1.3    0.4    0.4     13       64x1x1 at::native::vectorized_elementwise_kernel
 200 target  3        5808.4    15.9    0.4    0.4     13       4x18x1 nvjet_sm90_tst_64x8_64x16_4x1_v_bz_splitK_TNT
 201 target  3        5824.4     2.0    0.2    0.2     13       72x1x1 cublasLt::splitKreduce_kernel
 202 target  3        5826.8     6.2    0.5    0.5     13       16x4x1 sglang::anon::lean8s_kernel
 203 target  3        5833.4     8.1    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT
 204 target  3        5841.7     5.2    0.2    0.2     13        8x1x1 sglang::muse_spark_norm_residual_kernel
 205 target  3        5847.4    26.8    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT
 206 target  3        5847.6    32.0  -26.5    0.0    560       1x1x52 cutlass::Kernel2
 207 target  3        5874.1     1.9   -5.5    0.0     13      128x1x1 cublasLt::splitKreduce_kernel
 208 target  3        5879.9     3.9    3.8    0.3    560        1x1x1 cublasLt::splitKreduce_kernel
 209 target  3        5881.7     4.2   -2.0    0.0    560        8x1x1 sglang::muse_spark::routing_kernel
 210 target  3        5886.4     6.0    0.5    0.5     13        8x1x1 at::native::anon::vectorized_layer_norm_kernel
 211 target  3        5893.2   194.6    0.8    0.8     13      132x1x1 sglang::anon::moe_kernel
 212 target  3        6088.5    26.9    0.7    0.7     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT
 213 target  3        6115.5     4.0    0.0    0.0     13        8x1x1 sglang::muse_spark_norm_residual_kernel
 214 target  4        6119.9     1.3    0.4    0.4     13       64x1x1 at::native::vectorized_elementwise_kernel
 215 target  4        6121.7    15.9    0.5    0.5     13       4x18x1 nvjet_sm90_tst_64x8_64x16_4x1_v_bz_splitK_TNT
 216 target  4        6137.6     2.0    0.0    0.0     13       72x1x1 cublasLt::splitKreduce_kernel
 217 target  4        6140.2     6.2    0.5    0.5     13       16x4x1 sglang::anon::lean8s_kernel
 218 target  4        6146.8     8.5    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT
 219 target  4        6155.5     5.3    0.2    0.2     13        8x1x1 sglang::muse_spark_norm_residual_kernel
 220 target  4        6161.3    26.7    0.5    0.5     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_splitK_TNT
 221 target  4        6161.5    31.8  -26.5    0.0    560       1x1x52 cutlass::Kernel2
 222 target  4        6188.1     2.0   -5.2    0.0     13      128x1x1 cublasLt::splitKreduce_kernel
 223 target  4        6193.6     3.1    3.5    0.3    560        1x1x1 cublasLt::splitKreduce_kernel
 224 target  4        6194.7     4.2   -2.0    0.0    560        8x1x1 sglang::muse_spark::routing_kernel
 225 target  4        6199.7     6.0    0.9    0.9     13        8x1x1 at::native::anon::vectorized_layer_norm_kernel
 226 target  4        6206.1   168.7    0.4    0.4     13      132x1x1 sglang::anon::moe_kernel
 227 target  4        6375.7    26.9    0.9    0.9     13       2x64x1 nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT
 228 target  epi      6403.0     3.0    0.3    0.3     13      128x1x1 at::native::elementwise_kernel
 229 target  epi      6406.4     6.1    0.4    0.4     13        8x1x1 at::native::anon::vectorized_layer_norm_kernel
 230 target  epi      6412.9     2.4    0.4    0.4     13      256x1x1 at::native::elementwise_kernel
 231 target  epi      6415.8     2.9    0.4    0.4     13      128x1x1 at::native::unrolled_elementwise_kernel
 232 target  epi      6419.1     2.0    0.4    0.4     13      256x1x1 at::native::elementwise_kernel
 233 target  epi      6421.5     1.4    0.4    0.4     13       64x1x1 at::native::vectorized_elementwise_kernel
 234 target  epi      6423.3     1.2    0.4    0.4     13       64x1x1 at::native::vectorized_elementwise_kernel
 235 target  epi      6425.0     1.1    0.4    0.4     13       64x1x1 at::native::vectorized_elementwise_kernel
 236 target  epi      6426.6    10.7    0.4    0.4     13        8x1x1 at::native::anon::vectorized_layer_norm_kernel
 237 target  epi      6437.7     2.2    0.4    0.4     13       64x5x1 at::native::anon::CatArrayBatchedCopy_vectorized
 238 target  epi      6442.3     0.8    2.5    2.5     13              [memset 4B]
 239 target  epi      6446.6  1165.0    3.5    3.5     13       2x66x1 nvjet_sm90_tss_512x8_64x3_2x1_v_bz_TNT
 240 target  epi      7612.1     4.2    0.5    0.5     13     1579x1x1 at::native::vectorized_elementwise_kernel
 241 target  epi      7616.7     3.4    0.4    0.4     13     1579x1x1 softcap_inplace_logits_kernel
 242 eager            7622.8     1.2    2.7    2.7     13              [memset 32B]
 243 eager            7625.6    10.5    1.7    1.7     13       8x25x1 at::native::reduce_kernel
 244 eager            7638.2     1.8    2.1    2.1     13        1x1x1 _dflash_accept_bonus_contig_kernel
 245 eager            7642.0     1.0    2.1    2.1     13        1x1x1 at::native::vectorized_elementwise_kernel
 246 eager            7645.9     1.0    2.8    2.8     13        1x1x1 at::native::vectorized_elementwise_kernel
 247 eager            7649.7     1.1    2.8    2.8     13        1x1x1 at::native::vectorized_elementwise_kernel
 248 eager            7653.7     1.1    2.9    2.9     13        1x1x1 at::native::vectorized_elementwise_kernel
 249 eager            7657.6     1.7    2.8    2.8     13        1x1x1 at::native::unrolled_elementwise_kernel
 250 eager            7661.5     1.3    2.2    2.2     13        1x1x1 at::native::vectorized_elementwise_kernel
 251 eager            7665.4     1.9    2.6    2.6     13        1x1x1 at::native::index_elementwise_kernel
 252 eager            7669.3   233.3    2.0    2.0     13       2x64x1 nvjet_sm90_tst_128x8_64x12_2x1_v_bz_splitK_TNT
 253 eager            7675.4    29.5 -227.1    0.0     41        1x1x1 at::native::index_elementwise_kernel
 254 eager            7902.7     2.9  197.8    0.2     13      256x1x1 cublasLt::splitKreduce_kernel
 255 eager            7904.4     3.7   -1.2    0.0     13        8x1x1 memalign128oi64819281921_tensorptrbf16gmemalign16o81921_tensorptrbf16gmemalign128oi64819281921___T_0
 256 eager            7909.6    58.2    1.4    1.4     13       4x20x1 nvjet_sm90_tst_256x8_64x6_4x1_v_bz_splitK_NNT
 257 eager            7968.2     2.1    0.4    0.4     13      320x1x1 cublasLt::splitKreduce_kernel
 258 eager            7972.9     2.4    2.6    2.6     13        8x8x5 _fused_norm_rope_kernel_stacked
 259 eager            7976.5     1.7    1.2    1.2     13       1x8x16 set_kv_buffer_prefix_valid_tiled
 260 eager            7979.4     1.5    1.2    1.2     13       1x8x16 set_kv_buffer_prefix_valid_tiled
 261 eager            7982.0     1.5    1.1    1.1     13       1x8x16 set_kv_buffer_prefix_valid_tiled
 262 eager            7984.5     1.5    1.1    1.1     13       1x8x16 set_kv_buffer_prefix_valid_tiled
 263 eager            7987.1     1.5    1.1    1.1     13       1x8x16 set_kv_buffer_prefix_valid_tiled
 264 eager            7989.6     2.3    1.1    1.1     13        1x1x1 at::native::index_elementwise_kernel
 265 eager            7994.4     2.3    2.5    2.5     13        1x1x1 at::native::index_elementwise_kernel
 266 eager            7997.9     1.8    1.2    1.2     13        1x1x1 _prepare_dflash_draft_block_contig_kernel
 267 eager            8001.0     4.5    1.2    1.2     13       64x1x1 at::native::anon::indexSelectSmallIndex
 268 eager            8001.5     1.5   -4.0    0.0     57              [memcpy DtoH 64B]
 269 eager            8004.3     1.4    1.3    0.0     57              [memcpy DtoH 4B]
 270 eager            8006.6     5.7    0.9    0.9     13        8x1x1 at::native::anon::vectorized_layer_norm_kernel
 271 eager            8013.3     1.6    1.0    1.0     13        1x1x1 at::native::vectorized_elementwise_kernel
 272 eager            8015.9     1.5    1.1    1.1     13        1x1x1 at::native::vectorized_elementwise_kernel
 273 eager            8018.5     1.1    1.1    1.1     13              [memcpy DtoD 1B]
 274 eager            8020.5     1.3    1.0    1.0     13        5x1x1 _small_copy_kernel
 275 eager            8023.1     1.3    1.2    1.2     13              [memcpy DtoD 131072B]
 276 eager            8025.5     2.4    1.2    1.2     13      1x512x1 _fused_decode_metadata_kernel
 277 eager            8029.0     1.1    1.2    1.2     13        1x1x1 at::native::vectorized_elementwise_kernel
 278 eager            8031.2     1.0    1.2    1.2     13        1x1x1 at::native::vectorized_elementwise_kernel
```


## Appendix B: representative step at 4 requests (verify batch 32 tokens), every kernel in order (measured)

Representative step #39 (period 9323.8 us). Columns: index, segment (draft graph / eager / target graph), target layer (pro = prologue, epi = epilogue), start us from the step's first kernel, duration us, gap us to the previous op's end (start order), GPU idle us before it, stream, grid, kernel.

```
   # seg     layer     start     dur    gap   idle stream         grid name
   0 draft               0.0     2.5    0.0    0.0     13       32x1x1 memalign128oi64819281921_tensorptrbf16gmemalign16o81921_tensorptrbf16gmemalign128oi64819281921___T_0
   1 draft               3.2    15.8    0.7    0.7     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT
   2 draft              19.6     1.9    0.7    0.7     13       64x2x1 cublasLt::splitKreduce_kernel
   3 draft              22.0     2.0    0.4    0.4     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
   4 draft              24.5    64.3    0.5    0.5     13       4x20x1 nvjet_sm90_tst_256x32_64x5_4x1_v_bz_splitK_TNT
   5 draft              89.5     3.3    0.6    0.6     13      320x2x1 cublasLt::splitKreduce_kernel
   6 draft              93.2     3.1    0.4    0.4     13      32x72x1 _table_qk_norm_rope_kernel
   7 draft              97.3     1.6    1.1    1.1     13      128x1x1 sglang::store_kvcache_kernel
   8 draft              99.3     2.6    0.4    0.4     13      512x1x1 at::native::elementwise_kernel
   9 draft             102.3    23.3    0.4    0.4     13       40x4x1 ForwardSm90_object_at__tensor000o811121081_tensorptrbf16gmemalign16oi64div81i64div8i64div8_tensorp_0
  10 draft             126.6     3.7    1.0    1.0     13      256x1x4 ionForwardCombine_object_at__tensorptrf32gmemalign16o128i64div41i64div4i64div4_tensorptrf32gmemo1i_0
  11 draft             130.7    49.7    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT
  12 draft             180.6     1.6    0.3    0.3     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  13 draft             182.9     3.1    0.7    0.7     13       32x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
  14 draft             186.6    14.6    0.5    0.5     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT
  15 draft             202.0     1.8    0.7    0.7     13       64x2x1 cublasLt::splitKreduce_kernel
  16 draft             204.2     1.6    0.4    0.4     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  17 draft             206.2   327.8    0.4    0.4     13       2x66x1 nvjet_sm90_tst_256x32_64x5_2x1_v_bz_TNT
  18 draft             534.6     2.8    0.6    0.6     13      448x1x1 sglang::act_and_mul_kernel
  19 draft             537.9   165.5    0.4    0.4     13       2x64x1 nvjet_sm90_tst_128x32_64x10_2x1_v_bz_splitK_TNT
  20 draft             704.2     3.3    0.7    0.7     13      256x2x1 cublasLt::splitKreduce_kernel
  21 draft             707.9     1.6    0.4    0.4     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  22 draft             710.2     3.2    0.7    0.7     13       32x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
  23 draft             713.8    15.8    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT
  24 draft             730.3     1.7    0.7    0.7     13       64x2x1 cublasLt::splitKreduce_kernel
  25 draft             732.5     1.7    0.4    0.4     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  26 draft             734.6    62.7    0.4    0.4     13       4x20x1 nvjet_sm90_tst_256x32_64x5_4x1_v_bz_splitK_TNT
  27 draft             798.0     3.3    0.6    0.6     13      320x2x1 cublasLt::splitKreduce_kernel
  28 draft             801.7     2.9    0.4    0.4     13      32x72x1 _table_qk_norm_rope_kernel
  29 draft             805.6     1.5    0.9    0.9     13      128x1x1 sglang::store_kvcache_kernel
  30 draft             807.6     2.6    0.5    0.5     13      512x1x1 at::native::elementwise_kernel
  31 draft             810.7    22.6    0.4    0.4     13       40x4x1 ForwardSm90_object_at__tensor000o811121081_tensorptrbf16gmemalign16oi64div81i64div8i64div8_tensorp_0
  32 draft             834.3     3.8    1.0    1.0     13      256x1x4 ionForwardCombine_object_at__tensorptrf32gmemalign16o128i64div41i64div4i64div4_tensorptrf32gmemo1i_0
  33 draft             838.5    50.3    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT
  34 draft             888.8     1.7    0.0    0.0     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  35 draft             891.1     3.1    0.7    0.7     13       32x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
  36 draft             894.9    14.3    0.6    0.6     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT
  37 draft             909.8     1.8    0.6    0.6     13       64x2x1 cublasLt::splitKreduce_kernel
  38 draft             912.0     1.7    0.4    0.4     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  39 draft             914.3   330.3    0.6    0.6     13       2x66x1 nvjet_sm90_tst_256x32_64x5_2x1_v_bz_TNT
  40 draft            1245.2     2.9    0.6    0.6     13      448x1x1 sglang::act_and_mul_kernel
  41 draft            1248.6   164.8    0.5    0.5     13       2x64x1 nvjet_sm90_tst_128x32_64x10_2x1_v_bz_splitK_TNT
  42 draft            1413.9     2.9    0.6    0.6     13      256x2x1 cublasLt::splitKreduce_kernel
  43 draft            1417.3     1.6    0.4    0.4     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  44 draft            1419.5     3.2    0.6    0.6     13       32x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
  45 draft            1423.2    15.6    0.5    0.5     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT
  46 draft            1439.5     1.8    0.8    0.8     13       64x2x1 cublasLt::splitKreduce_kernel
  47 draft            1441.7     1.7    0.4    0.4     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  48 draft            1443.8    62.9    0.4    0.4     13       4x20x1 nvjet_sm90_tst_256x32_64x5_4x1_v_bz_splitK_TNT
  49 draft            1507.5     3.3    0.7    0.7     13      320x2x1 cublasLt::splitKreduce_kernel
  50 draft            1511.2     3.0    0.4    0.4     13      32x72x1 _table_qk_norm_rope_kernel
  51 draft            1515.2     1.6    0.9    0.9     13      128x1x1 sglang::store_kvcache_kernel
  52 draft            1517.2     2.5    0.4    0.4     13      512x1x1 at::native::elementwise_kernel
  53 draft            1520.1    23.2    0.4    0.4     13       40x4x1 ForwardSm90_object_at__tensor000o811121081_tensorptrbf16gmemalign16oi64div81i64div8i64div8_tensorp_0
  54 draft            1544.3     3.7    0.9    0.9     13      256x1x4 ionForwardCombine_object_at__tensorptrf32gmemalign16o128i64div41i64div4i64div4_tensorptrf32gmemo1i_0
  55 draft            1548.4    50.4    0.5    0.5     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT
  56 draft            1599.1     1.8    0.3    0.3     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  57 draft            1601.6     3.1    0.6    0.6     13       32x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
  58 draft            1605.3    14.5    0.6    0.6     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT
  59 draft            1620.4     1.8    0.6    0.6     13       64x2x1 cublasLt::splitKreduce_kernel
  60 draft            1622.6     1.7    0.4    0.4     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  61 draft            1624.8   330.1    0.5    0.5     13       2x66x1 nvjet_sm90_tst_256x32_64x5_2x1_v_bz_TNT
  62 draft            1955.5     2.9    0.6    0.6     13      448x1x1 sglang::act_and_mul_kernel
  63 draft            1958.9   164.7    0.6    0.6     13       2x64x1 nvjet_sm90_tst_128x32_64x10_2x1_v_bz_splitK_TNT
  64 draft            2124.3     3.1    0.6    0.6     13      256x2x1 cublasLt::splitKreduce_kernel
  65 draft            2127.8     1.8    0.4    0.4     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  66 draft            2130.2     3.2    0.6    0.6     13       32x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
  67 draft            2133.9    14.6    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT
  68 draft            2149.2     1.8    0.7    0.7     13       64x2x1 cublasLt::splitKreduce_kernel
  69 draft            2151.5     1.8    0.6    0.6     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  70 draft            2153.7    63.9    0.4    0.4     13       4x20x1 nvjet_sm90_tst_256x32_64x5_4x1_v_bz_splitK_TNT
  71 draft            2218.3     3.3    0.6    0.6     13      320x2x1 cublasLt::splitKreduce_kernel
  72 draft            2222.1     2.9    0.5    0.5     13      32x72x1 _table_qk_norm_rope_kernel
  73 draft            2225.9     1.5    0.9    0.9     13      128x1x1 sglang::store_kvcache_kernel
  74 draft            2227.8     2.5    0.4    0.4     13      512x1x1 at::native::elementwise_kernel
  75 draft            2231.0    21.6    0.6    0.6     13       40x4x1 ForwardSm90_object_at__tensor000o811121081_tensorptrbf16gmemalign16oi64div81i64div8i64div8_tensorp_0
  76 draft            2253.4     3.7    0.9    0.9     13      256x1x4 ionForwardCombine_object_at__tensorptrf32gmemalign16o128i64div41i64div4i64div4_tensorptrf32gmemo1i_0
  77 draft            2257.6    49.7    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT
  78 draft            2307.6     1.7    0.3    0.3     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  79 draft            2310.0     3.2    0.7    0.7     13       32x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
  80 draft            2313.6    14.5    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT
  81 draft            2329.2     1.8    1.1    1.1     13       64x2x1 cublasLt::splitKreduce_kernel
  82 draft            2331.4     1.7    0.4    0.4     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  83 draft            2333.5   327.9    0.4    0.4     13       2x66x1 nvjet_sm90_tst_256x32_64x5_2x1_v_bz_TNT
  84 draft            2662.0     2.9    0.6    0.6     13      448x1x1 sglang::act_and_mul_kernel
  85 draft            2665.4   164.8    0.5    0.5     13       2x64x1 nvjet_sm90_tst_128x32_64x10_2x1_v_bz_splitK_TNT
  86 draft            2830.8     3.1    0.6    0.6     13      256x2x1 cublasLt::splitKreduce_kernel
  87 draft            2834.4     1.8    0.4    0.4     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  88 draft            2836.8     3.2    0.6    0.6     13       32x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
  89 draft            2840.4    14.7    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT
  90 draft            2855.7     1.7    0.6    0.6     13       64x2x1 cublasLt::splitKreduce_kernel
  91 draft            2857.9     1.7    0.4    0.4     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
  92 draft            2860.0    63.1    0.4    0.4     13       4x20x1 nvjet_sm90_tst_256x32_64x5_4x1_v_bz_splitK_TNT
  93 draft            2923.7     3.3    0.6    0.6     13      320x2x1 cublasLt::splitKreduce_kernel
  94 draft            2927.4     3.1    0.4    0.4     13      32x72x1 _table_qk_norm_rope_kernel
  95 draft            2931.1     1.5    0.6    0.6     13      128x1x1 sglang::store_kvcache_kernel
  96 draft            2933.1     2.5    0.4    0.4     13      512x1x1 at::native::elementwise_kernel
  97 draft            2936.0    22.6    0.4    0.4     13       40x4x1 ForwardSm90_object_at__tensor000o811121081_tensorptrbf16gmemalign16oi64div81i64div8i64div8_tensorp_0
  98 draft            2959.5     3.6    0.9    0.9     13      256x1x4 ionForwardCombine_object_at__tensorptrf32gmemalign16o128i64div41i64div4i64div4_tensorptrf32gmemo1i_0
  99 draft            2963.5    49.7    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT
 100 draft            3013.4     1.7    0.3    0.3     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
 101 draft            3015.8     3.1    0.7    0.7     13       32x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
 102 draft            3019.6    15.1    0.7    0.7     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT
 103 draft            3035.6     1.8    0.9    0.9     13       64x2x1 cublasLt::splitKreduce_kernel
 104 draft            3037.9     1.7    0.4    0.4     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
 105 draft            3040.1   328.1    0.4    0.4     13       2x66x1 nvjet_sm90_tst_256x32_64x5_2x1_v_bz_TNT
 106 draft            3368.8     2.9    0.6    0.6     13      448x1x1 sglang::act_and_mul_kernel
 107 draft            3372.2   165.7    0.5    0.5     13       2x64x1 nvjet_sm90_tst_128x32_64x10_2x1_v_bz_splitK_TNT
 108 draft            3538.5     3.0    0.7    0.7     13      256x2x1 cublasLt::splitKreduce_kernel
 109 draft            3541.9     1.7    0.4    0.4     13      256x1x1 used_add_arange_bitwise_and_constant_pad_nd_ge_mul_scalar_tensor_select_slice_unsqueeze_view_where_0
 110 draft            3544.3     3.2    0.7    0.7     13       32x1x1 at__tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gmemalign128oi64819281921_tensorptrbf16gme_0
 111 draft            3548.2     2.8    0.6    0.6     13      448x1x1 at::native::elementwise_kernel
 112 draft            3553.7     1.2    2.6    2.6     13              [memset 4B]
 113 draft            3559.8  1162.7    5.0    5.0     13       2x66x1 nvjet_sm90_tst_512x32_64x3_2x1_v_bz_TNT
 114 draft            4722.8    58.7    0.3    0.3     13       56x1x1 flashinfer::sampling::RadixTopKKernel_Unified
 115 draft            4782.0     3.1    0.4    0.4     13       28x1x1 flashinfer::sampling::StableSortTopKByValueKernel
 116 draft            4785.5     2.2    0.4    0.4     13        1x1x1 at::native::unrolled_elementwise_kernel
 117 draft            4788.2     2.3    0.4    0.4     13        1x1x1 at::native::unrolled_elementwise_kernel
 118 draft            4790.9     1.2    0.4    0.4     13        1x1x1 at::native::vectorized_elementwise_kernel
 119 draft            4792.6     1.2    0.4    0.4     13        1x1x1 at::native::vectorized_elementwise_kernel
 120 draft            4794.3     1.5    0.5    0.5     13        1x1x1 at::native::vectorized_elementwise_kernel
 121 draft            4796.2     1.2    0.4    0.4     13        1x1x1 at::native::vectorized_elementwise_kernel
 122 draft            4797.9     3.4    0.4    0.4     13      448x1x1 at::native::elementwise_kernel
 123 draft            4801.7     5.3    0.4    0.4     13       8x10x1 nvjet_sm90_tst_64x8_64x16_2x4_h_bz_splitK_TNT
 124 draft            4807.6     1.9    0.6    0.6     13        8x2x1 cublasLt::splitKreduce_kernel
 125 draft            4809.8     1.7    0.4    0.4     13      224x1x1 triton_poi_fused_cat_expand_index_mul_slice_unsqueeze_0
 126 draft            4812.0     1.7    0.4    0.4     13      224x1x1 triton_poi_fused_index_1
 127 draft            4814.1     2.8    0.4    0.4     13       2x28x1 nvjet_sm90_tst_64x8_64x16_1x2_h_bz_TNT
 128 draft            4817.3     1.1    0.4    0.4     13       14x1x1 triton_poi_fused_add_permute_unsqueeze_view_2
 129 draft            4818.9     2.4    0.5    0.5     13        1x1x1 at::native::anon::distribution_elementwise_grid_stride_kernel
 130 draft            4821.7     4.8    0.4    0.4     13        4x1x1 _selector_walk_kernel
 131 draft            4827.0     1.0    0.5    0.5     13              [memcpy DtoD 112B]
 132 draft            4828.5     1.0    0.5    0.5     13              [memcpy DtoD 1792B]
 133 draft            4830.0     1.2    0.4    0.4     13              [memcpy DtoD 896B]
 134 eager            4834.7     1.6    3.5    3.5     13        1x1x1 at::native::elementwise_kernel
 135 eager            4839.4     1.2    3.2    3.2     13        1x1x1 at::native::elementwise_kernel
 136 eager            4843.4     1.6    2.7    2.7     13        5x1x1 _small_copy_kernel
 137 eager            4847.3     2.1    2.3    2.3     13        1x1x1 at::native::index_elementwise_kernel
 138 eager            4852.4     1.1    3.0    3.0     13        1x1x1 at::native::vectorized_elementwise_kernel
 139 eager            4856.7     1.0    3.2    3.2     13              [memcpy DtoD 256B]
 140 eager            4860.3     3.7    2.6    2.6     13     4x1024x1 _fused_decode_metadata_kernel
 141 eager            4866.4     1.1    2.3    2.3     13              [memcpy DtoD 256B]
 142 eager            4870.3     1.1    2.8    2.8     13              [memcpy DtoD 256B]
 143 eager            4873.5     3.4    2.2    2.2     41              [memcpy HtoD 16B]
 144 target  pro      4892.0     1.9   15.1   15.1     13       32x4x1 at::native::vectorized_gather_kernel
 145 target  pro      4894.3     6.6    0.4    0.4     13       32x1x1 at::native::anon::vectorized_layer_norm_kernel
 146 target  pro      4900.8     2.9   -0.1    0.0     13      512x1x1 at::native::unrolled_elementwise_kernel
 147 eager            4900.8     1.5   -2.8    0.0     41              [memcpy HtoD 16B]
 148 target  pro      4904.1     1.7    1.8    0.4     13      256x1x1 at::native::vectorized_elementwise_kernel
 149 eager            4905.2     2.5   -0.5    0.0     41        1x1x1 at::native::index_elementwise_kernel
 150 target  pro      4906.4     6.0   -1.3    0.0     13       32x1x1 at::native::reduce_kernel
 151 eager            4910.7     1.8   -1.6    0.0     41        4x1x1 assign_req_to_token_pool
 152 target  pro      4912.7     1.2    0.3    0.3     13        1x1x1 at::native::vectorized_elementwise_kernel
 153 target  pro      4914.3     1.2    0.4    0.4     13        1x1x1 at::native::vectorized_elementwise_kernel
 154 target  pro      4915.9     2.1    0.4    0.4     13     1024x1x1 at::native::elementwise_kernel
 155 target  pro      4918.5     4.5    0.4    0.4     13      512x1x1 at::native::elementwise_kernel
 156 target  0        4923.4     1.5    0.4    0.4     13      256x1x1 at::native::vectorized_elementwise_kernel
 157 target  0        4925.4    18.7    0.4    0.4     13       4x18x1 nvjet_sm90_tst_64x32_64x16_4x1_v_bz_splitK_TNT
 158 target  0        4944.6     2.1    0.6    0.6     13       72x2x1 cublasLt::splitKreduce_kernel
 159 target  0        4947.2    11.4    0.5    0.5     13       12x4x1 sglang::anon::attn8_kernel
 160 target  0        4959.1     9.0    0.5    0.5     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT
 161 target  0        4968.2     4.0    0.2    0.2     13       32x1x1 sglang::muse_spark_norm_residual_kernel
 162 target  0        4972.6    27.2    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT
 163 target  0        4972.8    30.1  -27.0    0.0    554        1x6x1 nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN
 164 target  0        4999.8     2.1   -3.1    0.0     13      128x2x1 cublasLt::splitKreduce_kernel
 165 target  0        5002.7     2.2    0.8    0.0    554        1x2x1 cublasLt::splitKreduce_kernel
 166 target  0        5005.3     4.3    0.4    0.4    554        1x6x1 nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN
 167 target  0        5009.8     1.8    0.2    0.2    554        1x2x1 cublasLt::splitKreduce_kernel
 168 target  0        5012.1     1.1    0.4    0.4    554        1x1x1 at::native::vectorized_elementwise_kernel
 169 target  0        5013.4     2.7    0.2    0.2    554       32x1x1 sglang::muse_spark::routing_kernel
 170 target  0        5016.5     6.2    0.4    0.4     13       32x1x1 at::native::anon::vectorized_layer_norm_kernel
 171 target  0        5023.1   445.7    0.4    0.4     13      132x1x1 sglang::anon::moe_kernel
 172 target  0        5469.5    25.9    0.6    0.6     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT
 173 target  0        5495.4     4.9    0.0    0.0     13       32x1x1 sglang::muse_spark_norm_residual_kernel
 174 target  1        5500.7     1.6    0.4    0.4     13      256x1x1 at::native::vectorized_elementwise_kernel
 175 target  1        5503.0    16.8    0.7    0.7     13       4x18x1 nvjet_sm90_tst_64x32_64x16_4x1_v_bz_splitK_TNT
 176 target  1        5519.8     2.1    0.0    0.0     13       72x2x1 cublasLt::splitKreduce_kernel
 177 target  1        5522.3    32.1    0.4    0.4     13       2x64x1 sglang::anon::attn8w_kernel
 178 target  1        5554.9     8.8    0.5    0.5     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT
 179 target  1        5563.9     4.0    0.2    0.2     13       32x1x1 sglang::muse_spark_norm_residual_kernel
 180 target  1        5568.4    27.6    0.5    0.5     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT
 181 target  1        5568.6    30.1  -27.4    0.0    554        1x6x1 nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN
 182 target  1        5596.0     2.1   -2.7    0.0     13      128x2x1 cublasLt::splitKreduce_kernel
 183 target  1        5598.8     2.0    0.6    0.0    554        1x2x1 cublasLt::splitKreduce_kernel
 184 target  1        5601.4     4.4    0.6    0.6    554        1x6x1 nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN
 185 target  1        5606.0     1.9    0.1    0.1    554        1x2x1 cublasLt::splitKreduce_kernel
 186 target  1        5608.3     1.1    0.4    0.4    554        1x1x1 at::native::vectorized_elementwise_kernel
 187 target  1        5609.5     2.6    0.1    0.1    554       32x1x1 sglang::muse_spark::routing_kernel
 188 target  1        5612.6     6.2    0.5    0.5     13       32x1x1 at::native::anon::vectorized_layer_norm_kernel
 189 target  1        5619.2   423.0    0.4    0.4     13      132x1x1 sglang::anon::moe_kernel
 190 target  1        6042.7    26.6    0.5    0.5     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT
 191 target  1        6069.3     4.7    0.0    0.0     13       32x1x1 sglang::muse_spark_norm_residual_kernel
 192 target  2        6074.5     1.5    0.4    0.4     13      256x1x1 at::native::vectorized_elementwise_kernel
 193 target  2        6076.5    16.4    0.4    0.4     13       4x18x1 nvjet_sm90_tst_64x32_64x16_4x1_v_bz_splitK_TNT
 194 target  2        6092.9     2.2   -0.1    0.0     13       72x2x1 cublasLt::splitKreduce_kernel
 195 target  2        6095.6    11.6    0.5    0.5     13       12x4x1 sglang::anon::attn8_kernel
 196 target  2        6107.7     8.7    0.5    0.5     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT
 197 target  2        6116.6     4.0    0.2    0.2     13       32x1x1 sglang::muse_spark_norm_residual_kernel
 198 target  2        6121.1    28.3    0.5    0.5     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT
 199 target  2        6121.3    30.1  -28.1    0.0    554        1x6x1 nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN
 200 target  2        6149.5     2.2   -2.0    0.0     13      128x2x1 cublasLt::splitKreduce_kernel
 201 target  2        6151.4     2.1   -0.3    0.0    554        1x2x1 cublasLt::splitKreduce_kernel
 202 target  2        6154.0     4.5    0.4    0.4    554        1x6x1 nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN
 203 target  2        6158.6     1.9    0.1    0.1    554        1x2x1 cublasLt::splitKreduce_kernel
 204 target  2        6161.1     1.2    0.6    0.6    554        1x1x1 at::native::vectorized_elementwise_kernel
 205 target  2        6162.5     2.7    0.2    0.2    554       32x1x1 sglang::muse_spark::routing_kernel
 206 target  2        6165.6     6.0    0.4    0.4     13       32x1x1 at::native::anon::vectorized_layer_norm_kernel
 207 target  2        6172.0   405.9    0.4    0.4     13      132x1x1 sglang::anon::moe_kernel
 208 target  2        6578.6    26.6    0.6    0.6     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT
 209 target  2        6605.0     4.7   -0.1    0.0     13       32x1x1 sglang::muse_spark_norm_residual_kernel
 210 target  3        6610.1     1.6    0.4    0.4     13      256x1x1 at::native::vectorized_elementwise_kernel
 211 target  3        6612.4    16.5    0.7    0.7     13       4x18x1 nvjet_sm90_tst_64x32_64x16_4x1_v_bz_splitK_TNT
 212 target  3        6628.9     2.0    0.0    0.0     13       72x2x1 cublasLt::splitKreduce_kernel
 213 target  3        6631.6    11.7    0.6    0.6     13       12x4x1 sglang::anon::attn8_kernel
 214 target  3        6643.7     8.6    0.4    0.4     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT
 215 target  3        6652.6     4.1    0.2    0.2     13       32x1x1 sglang::muse_spark_norm_residual_kernel
 216 target  3        6657.2    27.4    0.6    0.6     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT
 217 target  3        6657.5    29.2  -27.1    0.0    554        1x6x1 nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN
 218 target  3        6684.6     2.2   -2.0    0.0     13      128x2x1 cublasLt::splitKreduce_kernel
 219 target  3        6686.7     2.1   -0.2    0.0    554        1x2x1 cublasLt::splitKreduce_kernel
 220 target  3        6689.2     4.4    0.4    0.4    554        1x6x1 nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN
 221 target  3        6693.8     1.9    0.1    0.1    554        1x2x1 cublasLt::splitKreduce_kernel
 222 target  3        6696.1     1.1    0.4    0.4    554        1x1x1 at::native::vectorized_elementwise_kernel
 223 target  3        6697.3     2.7    0.2    0.2    554       32x1x1 sglang::muse_spark::routing_kernel
 224 target  3        6700.6     6.1    0.6    0.6     13       32x1x1 at::native::anon::vectorized_layer_norm_kernel
 225 target  3        6707.2   424.4    0.4    0.4     13      132x1x1 sglang::anon::moe_kernel
 226 target  3        7132.3    27.5    0.7    0.7     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT
 227 target  3        7159.6     4.6   -0.1    0.0     13       32x1x1 sglang::muse_spark_norm_residual_kernel
 228 target  4        7164.7     1.6    0.4    0.4     13      256x1x1 at::native::vectorized_elementwise_kernel
 229 target  4        7166.8    17.1    0.5    0.5     13       4x18x1 nvjet_sm90_tst_64x32_64x16_4x1_v_bz_splitK_TNT
 230 target  4        7183.8     2.1   -0.0    0.0     13       72x2x1 cublasLt::splitKreduce_kernel
 231 target  4        7186.6    11.5    0.7    0.7     13       12x4x1 sglang::anon::attn8_kernel
 232 target  4        7198.6     8.7    0.5    0.5     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT
 233 target  4        7207.4     4.0    0.2    0.2     13       32x1x1 sglang::muse_spark_norm_residual_kernel
 234 target  4        7212.0    28.9    0.6    0.6     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_splitK_TNT
 235 target  4        7212.2    28.2  -28.7    0.0    554        1x6x1 nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN
 236 target  4        7240.5     2.2    0.1    0.0    554        1x2x1 cublasLt::splitKreduce_kernel
 237 target  4        7241.0     2.2   -1.6    0.0     13      128x2x1 cublasLt::splitKreduce_kernel
 238 target  4        7243.1     4.5   -0.1    0.0    554        1x6x1 nvjet_sm90_tss_32x64_64x16_1x1_h_bz_splitK_NNN
 239 target  4        7247.7     1.9    0.2    0.2    554        1x2x1 cublasLt::splitKreduce_kernel
 240 target  4        7250.1     1.2    0.4    0.4    554        1x1x1 at::native::vectorized_elementwise_kernel
 241 target  4        7251.4     2.7    0.2    0.2    554       32x1x1 sglang::muse_spark::routing_kernel
 242 target  4        7254.9     6.0    0.8    0.8     13       32x1x1 at::native::anon::vectorized_layer_norm_kernel
 243 target  4        7261.3   335.8    0.4    0.4     13      132x1x1 sglang::anon::moe_kernel
 244 target  4        7597.8    26.3    0.6    0.6     13       2x64x1 nvjet_sm90_tst_64x32_64x16_2x1_v_bz_TNT
 245 target  epi      7624.4     3.1    0.3    0.3     13      512x1x1 at::native::elementwise_kernel
 246 target  epi      7628.0     6.1    0.4    0.4     13       32x1x1 at::native::anon::vectorized_layer_norm_kernel
 247 target  epi      7634.5     3.3    0.4    0.4     13     1024x1x1 at::native::elementwise_kernel
 248 target  epi      7638.3     2.9    0.4    0.4     13      512x1x1 at::native::unrolled_elementwise_kernel
 249 target  epi      7641.6     2.2    0.4    0.4     13     1024x1x1 at::native::elementwise_kernel
 250 target  epi      7644.2     1.7    0.4    0.4     13      256x1x1 at::native::vectorized_elementwise_kernel
 251 target  epi      7646.3     1.4    0.4    0.4     13      256x1x1 at::native::vectorized_elementwise_kernel
 252 target  epi      7648.1     1.3    0.4    0.4     13      256x1x1 at::native::vectorized_elementwise_kernel
 253 target  epi      7649.9    10.5    0.4    0.4     13       32x1x1 at::native::anon::vectorized_layer_norm_kernel
 254 target  epi      7660.9     3.1    0.4    0.4     13      256x5x1 at::native::anon::CatArrayBatchedCopy_vectorized
 255 target  epi      7668.7     0.8    4.7    4.7     13              [memset 4B]
 256 target  epi      7673.1  1180.5    3.6    3.6     13       2x66x1 nvjet_sm90_tss_512x32_64x3_2x1_v_bz_TNT
 257 target  epi      8853.9    13.1    0.4    0.4     13     6314x1x1 at::native::vectorized_elementwise_kernel
 258 target  epi      8867.3    10.6    0.4    0.4     13     6314x1x1 softcap_inplace_logits_kernel
 259 eager            8880.6     1.2    2.7    2.7     13              [memset 128B]
 260 eager            8884.1    18.0    2.2    2.2     13      32x17x1 at::native::reduce_kernel
 261 eager            8904.9     1.8    2.8    2.8     13        4x1x1 _dflash_accept_bonus_contig_kernel
 262 eager            8908.7     1.0    2.0    2.0     13        1x1x1 at::native::vectorized_elementwise_kernel
 263 eager            8912.5     1.1    2.7    2.7     13        1x1x1 at::native::vectorized_elementwise_kernel
 264 eager            8916.3     1.0    2.8    2.8     13        1x1x1 at::native::vectorized_elementwise_kernel
 265 eager            8920.1     1.1    2.8    2.8     13        1x1x1 at::native::vectorized_elementwise_kernel
 266 eager            8924.0     1.8    2.8    2.8     13        1x1x1 at::native::unrolled_elementwise_kernel
 267 eager            8928.0     1.3    2.2    2.2     13        1x1x1 at::native::vectorized_elementwise_kernel
 268 eager            8931.9     2.1    2.6    2.6     13        1x1x1 at::native::index_elementwise_kernel
 269 eager            8936.1   249.3    2.1    2.1     13       2x66x1 nvjet_sm90_tst_192x32_64x7_2x1_v_bz_splitK_TNT
 270 eager            9120.5     8.0  -65.0    0.0     41        1x1x1 at::native::index_elementwise_kernel
 271 eager            9185.7     3.5   57.2    0.2     13      256x2x1 cublasLt::splitKreduce_kernel
 272 eager            9188.0     3.6   -1.1    0.0     13       32x1x1 memalign128oi64819281921_tensorptrbf16gmemalign16o81921_tensorptrbf16gmemalign128oi64819281921___T_0
 273 eager            9194.4    61.6    2.8    2.8     13       4x20x1 nvjet_sm90_tst_256x32_64x5_4x1_v_bz_splitK_NNT
 274 eager            9256.4     3.3    0.4    0.4     13      320x2x1 cublasLt::splitKreduce_kernel
 275 eager            9261.0     2.7    1.3    1.3     13       32x8x5 _fused_norm_rope_kernel_stacked
 276 eager            9264.8     1.8    1.2    1.2     13       4x8x16 set_kv_buffer_prefix_valid_tiled
 277 eager            9267.9     1.5    1.2    1.2     13       4x8x16 set_kv_buffer_prefix_valid_tiled
 278 eager            9270.6     1.5    1.2    1.2     13       4x8x16 set_kv_buffer_prefix_valid_tiled
 279 eager            9273.2     1.5    1.2    1.2     13       4x8x16 set_kv_buffer_prefix_valid_tiled
 280 eager            9275.8     1.5    1.1    1.1     13       4x8x16 set_kv_buffer_prefix_valid_tiled
 281 eager            9278.4     2.4    1.1    1.1     13        1x1x1 at::native::index_elementwise_kernel
 282 eager            9283.1     2.3    2.3    2.3     13        1x1x1 at::native::index_elementwise_kernel
 283 eager            9286.5     1.6    1.1    1.1     13        4x1x1 _prepare_dflash_draft_block_contig_kernel
 284 eager            9287.4     2.4   -0.7    0.0     57              [memcpy DtoH 256B]
 285 eager            9289.3     1.9   -0.4    0.0     13       32x4x1 at::native::vectorized_gather_kernel
 286 eager            9291.2     1.7   -0.1    0.0     57              [memcpy DtoH 16B]
 287 eager            9292.4     6.0   -0.4    0.0     13       32x1x1 at::native::anon::vectorized_layer_norm_kernel
 288 eager            9299.5     1.4    1.1    1.1     13        1x1x1 at::native::vectorized_elementwise_kernel
 289 eager            9302.2     1.4    1.3    1.3     13        1x1x1 at::native::vectorized_elementwise_kernel
 290 eager            9304.6     1.1    1.0    1.0     13              [memcpy DtoD 4B]
 291 eager            9306.8     1.3    1.2    1.2     13        5x1x1 _small_copy_kernel
 292 eager            9309.2     1.4    1.0    1.0     13              [memcpy DtoD 524288B]
 293 eager            9311.7     2.6    1.1    1.1     13      4x512x1 _fused_decode_metadata_kernel
 294 eager            9315.3     1.1    1.1    1.1     13        1x1x1 at::native::vectorized_elementwise_kernel
 295 eager            9317.6     1.0    1.2    1.2     13        1x1x1 at::native::vectorized_elementwise_kernel
```


## Appendix C: files (all in `/home/ubuntu/okc-work/serving/rig/decode_anatomy/`)

- `run_anatomy.sh`: capture script (queues for an idle rig, port 30123, own nsys session, two windows, stops the server, exports sqlite)
- `c1.nsys-rep` / `c1.sqlite`, `c4.nsys-rep` / `c4.sqlite`: the traces
- `analyze.py`: step / layer split, per-position medians, chains, totals (`--dump-step K` prints another step, `--list-graphs`)
- `roles.py`, `report.py`: role mapping and markdown tables; `tables.md`: every layer (0-4) at both loads with per-layer memory floors
- `c1.analysis.txt`, `c4.analysis.txt`: full analyzer output (all segments, all chains); `c1.json`, `c4.json`: the same as data
- `step-c1.txt`, `step-c4.txt`: the representative steps (Appendix A and B)
- `server.log`, `load-*.out`, `load-*.json`, `run.out`: server log (verify-attention plan lines), load results, capture log
