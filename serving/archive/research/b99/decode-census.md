# b99: decode-step and later-turn-prefill kernel census of snap-PL9q9 (rig, Nov 18)

Tree `snap-PL9q9/python/sglang` (read-only; nothing was changed in it). All numbers are from nsys traces with
`--cuda-graph-trace=node` (kernels inside graph replays are visible). **Measured** = read off the trace;
**inferred** = from reading the code. Times are means over steady steps unless marked.

## 0. Setup, and what transfers to the judge

| run | model | ranks | flags (beyond `rig/launch.sh` defaults) | load | trace |
|---|---|---|---|---|---|
| TP1 (times valid) | `muse-L5-rank32` | 1 | `--swa-full-tokens-ratio 0.15 --min-free-slots-delay 12`, `NO_HICACHE=1`, `--cuda-graph-max-bs-prefill 2048` | c1: 1 conversation x 4 turns (first 74,160 tok, 753 new + 220 out per turn); c4: 4 x 3 turns (first 50,000) | `tp1-c1.sqlite` (204 steady bs1 steps), `tp1-c4.sqlite` (149 steady bs4 steps) |
| TP4 (names only) | `muse-L5-e128h64` | 4 on one card | the same + `--enable-layernorm-sp --layernorm-sp-lend-experts --layernorm-sp-pipeline-pull --layernorm-sp-pipeline-part-tokens 8192 --max-prefill-tokens 16384 --cuda-graph-max-bs-decode 8`, `CHUNKED_PREFILL=16384`, `RIG_LAZY=1` | c1: 1 x 3 turns (first 20,000); c4: 4 x 2 (first 12,000) | `tp4-c1.sqlite`, `tp4-c4.sqlite` (rank pids 297099144986624 / 297099178541056) |

Why `-rank32` and not `-e64` / `-none` for TP1: `-rank32` is exactly one judge rank's attention and expert shapes
(16 q heads, 2 KV heads, 32 local experts, hidden 8192, expert width 4096), so the TP1 graph uses the same kernel
variants as a judge rank (verify attention `lean8s`/`attn8`/`attn8w` plans, the one-launch `moe_kernel`, the same QKV /
o_proj GEMM shapes). `-e64` would give 64 local experts (the experts kernel's fixed-shape path requires 32 and would
fall back to Marlin) and `-none` 128 heads / 256 experts (neither fits nor matches a rank). Acceptance is simulated
(`ACC_LEN=4.05`, fixed tokens), dummy weights.

TP1 vs a judge rank (inferred): (1) the router GEMM reads [32 x 8192] fp32 here, [256 x 8192] (8 MB) on a judge rank;
(2) pooler / unpooler / LM head / drafter / draft-KV GEMMs are full width here, 1/8 on the judge; (3) all 8 routes of
a token are local here (experts kernel ~4x a judge rank's work); (4) no collectives; (5) all 5 rig layers are DFlash
capture layers (judge: layers 1, 16, 30, 44, 59 of 62), so the aux cast runs in every rig layer and the last layer's
tap duplicates the final-norm cast (rig-only); (6) simulated acceptance adds 6 eager kernels per step (rig-only).

The TP4 rig run uses NCCL between processes (no custom all-reduce, no multicast), so its collectives are
`ncclDevKernel_*` and the pooler / unpooler fall back to full-width GEMMs. The judge's TP8 path (inferred from
`gemm_ag_supported` / `all_gather_norm_residual_supported`, `muse_spark.py:996-1010, 895-902, 1394-1401`): pooler =
`gemm_local` slice GEMM + multicast `all_gather` kernel; o_proj and expert output = custom all-reduce v2; unpooler =
`gemm_local` slice GEMM + `all_gather_norm_residual` (replaces the FFN boundary kernel).

**The CPU is never the bottleneck in decode** (measured, `launch_lag.py`): every launch, graph or eager, is issued
5-12 ms before the GPU runs it. So every gap below is GPU-side latency (graph node ~0.45 us, eager kernel 1.3-3.4 us,
target-graph entry 15 us), and removing one op saves its duration plus about one gap.

## 1. Kernel lists

Columns: pos, kernel, stream (graph-internal stream ids: 13 = the stream the step starts on), grid, **mean us**,
**mean gap to the next op** (next start - this end, in start order; negative = overlaps the next op on another
stream), call site (file:line in `snap-PL9q9/python/sglang`). `muse_spark.py` = `srt/models/muse_spark.py`.

### 1.1 One verify layer, TP1, 1 request (8 tokens) - layer 2 (sliding); 15 launches, wall 324 us

| pos | kernel | stream | grid | mean us | gap> us | call site |
|---|---|---|---|---|---|---|
| 0 | `vectorized_elementwise_kernel` | 13 | 64x1x1 | 1.35 | 0.50 | DFlash tap of the PREVIOUS layer: `stream.to(bf16)` `muse_spark.py:1647` (only after the 5 capture layers on the judge; in layer 0 this slot is the input norm's `.to(bf16)`, `:1412`) |
| 1 | `nvjet tst_64x8_64x16_4x1 splitK` | 13 | 4x18x1 | 16.03 | 0.08 | QKV+o-gate GEMM [2304 x 8192] `self.qkv_proj` `:565` |
| 2 | `splitKreduce_kernel` | 13 | 72x1x1 | 1.98 | 0.52 | cuBLAS split-K reduce of pos 1 |
| 3 | `sglang::lean8s_kernel` | 13 | 16x4x1 | 6.00 | 0.46 | fused verify attention (QK-norm, RoPE, FP8 KV store, attention, o-norm x gate) `:570` |
| 4 | `nvjet tst_64x8_64x16_2x1` | 13 | 2x64x1 | 8.24 | 0.55 | o_proj [8192 x 1024] `:573` (TP>1: + all-reduce) |
| 5 | `sglang::muse_spark_norm_residual_kernel` | 13 | 8x1x1 | 5.16 | 0.42 | attn boundary (post-norm, gated residual, pre-FFN norm, fp32 router input) `:1383` |
| 6 | `cutlass::Kernel2` (TF32, split-K 52) | 13 | 1x1x52 | 9.25 | -9.05 | router logits fp32 `MuseSpark1xRouter.forward` `:294`, issued on the side stream `:971-980` |
| 7 | `nvjet tst_64x8_64x16_2x1 splitK` | 453 | 2x64x1 | 28.19 | -18.02 | pooler [4096 x 8192] `bf16_gemm_dispatch` `:1008` (judge: `gemm_ag` `:1006`) |
| 8 | `splitKreduce_kernel` | 13 | 1x1x1 | 16.88 | -10.94 | router split-K reduce (one CTA, queued behind the pooler's 128 CTAs) |
| 9 | `sglang::muse_spark::routing_kernel` | 13 | 8x1x1 | 13.07 | -0.90 | fused routing `:981` (also writes the unused packed ids, `want_packed=True`) |
| 10 | `splitKreduce_kernel` | 453 | 128x1x1 | 1.94 | 0.46 | pooler split-K reduce |
| 11 | `vectorized_layer_norm_kernel` | 453 | 8x1x1 | 6.08 | 0.44 | pre-expert RMSNorm, torch `F.rms_norm` `:1023` -> `muse_spark_layers.py:117` (`normed_early`, Marlin path) |
| 12 | `sglang::moe_kernel` | 13 | 132x1x1 | 214.48 | 0.82 | NVFP4 experts `muse_spark_fp4_moe.py:580` via `_forward_marlin` `:618`, from `:1050` |
| 13 | `nvjet tst_64x8_64x16_2x1` | 13 | 2x64x1 | 26.17 | 0.04 | unpooler [8192 x 4096] `:903` (judge: `gemm_local` `:901`) |
| 14 | `sglang::muse_spark_norm_residual_kernel` | 13 | 8x1x1 | 4.24 | 0.47 | FFN boundary + next layer's input norm `:1406` (judge: `all_gather_norm_residual` `:1395`) |

Layer 1 (full attention) is identical except pos 3 = `attn8_kernel` (8x15x1) 21.39 us. Layer 4 (last) has 14
launches: its FFN boundary is unfused and runs in the epilogue. Critical path (measured, `branch_crit.py`): the
experts kernel starts 38.1 us after the attn boundary ends; the pooler branch (pooler + reduce + norm) ends at 37.6 us,
the router branch at 30.0 us, so at TP1 the pooler branch is critical (on a judge rank the pooler is 1/8 wide and the
router reads 8 MB, so the router branch is probably critical there; not measurable here). The `.to(int32)` /
`.to(float32)` / `.contiguous()` calls in `MuseSparkFp4Experts._forward_experts_kernel` (`muse_spark_fp4_moe.py:581-583`)
launch nothing: the routing op already returns contiguous int32 ids and fp32 weights (`muse_spark_routing_jit.py`),
and no kernel appears between pos 9/11 and pos 12.

### 1.2 Same layer, TP1, 4 requests (32 tokens); 18 launches, wall 535 us

Differences from 1.1: attention = `attn8_kernel` 11.21 us (sliding) / `attn8w_kernel` 45.82 us (full); the router
switches to split-bf16 (`_use_split_bf16_router`, `:233`): pos 6 hi GEMM `nvjet tss_32x64 splitK` 12.12 us (`:286`),
pos 8 reduce 13.51, pos 9 lo GEMM 5.46 (`:287`), pos 11 reduce 1.97, pos 13 `acc += lo` `vectorized_elementwise`
1.53 us (`:287`), pos 14 routing 2.71. Other kernels as in 1.1 (QKV 16.77 + reduce 2.16, o_proj 8.69, boundary 4.02,
pooler 28.65 + reduce 2.30, pre-expert norm 6.82, experts 416.77, unpooler 26.57, FFN boundary 4.93, aux cast 1.58).
Router branch ends 37.4 us after the boundary, pooler branch 39.0 us: both near-critical.

### 1.3 The step outside the layers, TP1 (1 request; 4-request values in brackets where they differ)

Per-step totals (measured, means): 1 request = 279 launches, 8,012 us wall, 231 us GPU idle; 4 requests = 296
launches, 9,280 us, 224 us idle.

| part | launches | kernel us | GPU idle us | wall us |
|---|---|---|---|---|
| draft graph (5 drafter layers, draft LM head, DFlash2 selector) | 132 [134] | 4,627 [4,765] | 80 [81] | 4,706 [4,846] |
| eager verify prep (between the graphs) | 10 | 16 [17] | 30 [30] | 42 [43] |
| target-graph entry (idle before its first node) | - | - | 15.3 [15.2] | - |
| target prologue (in graph) | 9 | 30 [28] | 19 [18] | 34 [31] |
| 5 target layers | 74 [89] | 1,731 [2,795] | 24 [20] | 1,560 [2,634] |
| target epilogue (in graph) | 14 | 1,209 [1,245] | 12 [11] | 1,221 [1,256] |
| eager tail (argmax, accept, draft-KV write, next-step prep) | 37 | 385 [398] | 67 [64] | 425 [447] |

Draft-graph entry idle is 5.0 us, target-graph entry 15.3 us (measured, `graph_entry_idle.py`): the target graph's
launch costs ~10 us more than the draft graph's (hypothesis, untested: its two-stream fork/join).

**Target prologue** (in graph): 0 `indexSelectSmallIndex` 5.82 [`vectorized_gather` 1.90] embedding (omni
`_NormalizedEmbedding`, `srt/models/muse_spark_omni.py:128`; TP>1: `_vocab_parallel_embedding_kernel` + all-reduce);
1 `vectorized_layer_norm` 7.08 embed_norm (same line); 2 `direct_copy` 3.40 `hidden_states.to(fp32)` `muse_spark.py:1639`;
3-8 six torch kernels 13.9 us (pow 1.45, mean 3.65, +eps 1.16, rsqrt 1.25, mul 2.00, mul-weight 4.54): layer 0's
input RMSNorm on the fp32 stream with a bf16 weight, which `F.rms_norm` runs as its composite
(`self_attn_input_norm` `:1412` -> `muse_spark_layers.py:117`); its `.to(bf16)` is layer 0's pos 0.

**Target epilogue** (in graph): 0-5 last layer's unfused post-FFN norm + gated residual, 6 torch kernels 13.4 us
(`weight*x` 3.04 `muse_spark_layers.py:127`, `rms_norm` 6.02 `:132`, `alpha*stream` 2.52, `branch.to(fp32)` 3.01,
`beta*branch` 2.17, add 1.40, `muse_spark_layers.py:187`; called from `muse_spark.py:1403`); 6 tap cast of the last
layer 1.28 (`:1647`, rig-only); 7 `norm_input = stream.to(bf16)` 1.21 (`:1648`); 8 final norm 10.79 (`:1649`);
9 `CatArrayBatchedCopy` 2.18 [3.15] packing the 5 taps (`pack_aux_hidden_states`, `srt/layers/aux_hidden_states.py:102`,
from the logits processor); 10 memset 4 B 0.94 (gap after 9: 3.11); 11 LM head 1,167 [1,184] (8x a rank's);
12 `logits.mul_(logit_scale)` 4.25 [13.31] (`srt/layers/logits_processor.py:1010`); 13 `softcap_inplace_logits_kernel`
3.30 [10.85] (TP1-only path; TP>1 defers the softcap to the tail's `softcap_row_argmax`).

**Eager verify prep** (gaps 2.3-3.4 us each): 0 DtoD 8 B [1x1x1 copy kernel] `draft_tokens[:, 0].copy_(block_ids[:, 0])`
`srt/speculative/dflash_worker_v2.py:2811`; 1 DtoD 56 B [kernel] `draft_tokens[:, 1:].copy_(draft_next)` `:2812`;
2 `_small_copy_kernel` (grid 5x1x1: the graph runner's batched copy of 5 small inputs, `try_small_copy`,
`srt/model_executor/runner_utils/buffers.py:51` / `kernels/ops/memory/small_copy.py:126`), 3 `index_elementwise`,
4 `vectorized_elementwise`, 5 DtoD 64 B, 6 `_fused_decode_metadata_kernel` (`kernels/ops/attention/metadata.py:557`),
7-8 DtoD 64 B x2, all from `prepare_for_verify` -> `ForwardBatch.init_new` + `decode_cuda_graph_runner.load_batch`
(`srt/speculative/dflash_info.py:105-127`); the three 64 B copies are 8 x int64 per-tensor copies into the graph's
static inputs (input_ids / positions / out_cache_loc; `decode_cuda_graph_runner.py:1914-1916` for the first two);
9 HtoD 4 B on the scheduler stream, then the 15 us graph entry. Positions 3-5 and 7-8 are call-site **inferred**
(the Python-backtrace capture, `run_pybt.sh`, recorded no Python frames; see section 5).

**Eager tail** (37 launches): 0 memset 32 B [128 B]; 1 `reduce_kernel` 10.44 [18.23] = `torch.argmax` of the verify
logits (`dflash_worker_v2.py:2227`, TP1 path; TP>1: `_softcap_row_argmax_kernel` + NCCL all-gather + argmax + gather +
`.long()` = `logits_processor.py:1103-1120`, then the SpecTpSync **broadcast** `dflash_worker_v2.py:2229`);
2 `_dflash_accept_bonus_contig_kernel` 1.77 (`:2239`); 3-8 rig-only simulated acceptance (`fill_` x4, `commit_lens.to`,
add; `dflash_utils.py:878-883`, `dflash_worker_v2.py:2971`), 7.3 us of kernels + ~19 us of gaps; 9 `index_elementwise`
2.18; 10 context fc GEMM 233 [246] (draft-KV materialization, `srt/models/dflash.py:871`; judge: 1/8 slice +
multimem gather); 11 `index_elementwise` on the scheduler stream (overlaps); 12 reduce; 13 CuTe RMSNorm 3.32
(`hidden_norm`, `dflash.py:876`); 14 stacked K/V GEMM 58.4; 15 reduce; 16 `_fused_norm_rope_kernel_stacked` 2.15;
17-21 `set_kv_buffer_prefix_valid_tiled` x5, 1.45-1.73 each + 1.3 gaps (one per drafter layer,
`dflash_worker_v2.py:2060` via `_fused_kv_helper.materialize`); 22-23 `index_elementwise` x2; 24
`_prepare_dflash_draft_block_contig_kernel` (`:2518`); 25 DtoH 64 B [256 B] out tokens and 27 DtoH 4 B [16 B] commit
lengths (scheduler stream); 26 `indexSelectSmallIndex` 4.61 + 28 `vectorized_layer_norm` 5.63 = the noise embedding
through the omni `_NormalizedEmbedding` (`dflash_worker_v2.py:2579`; TP>1: + an eager all-reduce); 29-31 two 1x1x1
kernels + DtoD 1 B [4 B] = `_SelectorDraftSampler.stage_sampling_params` (`dflash_worker_v2.py:287-296`: clamp of the
temperatures, `top_ks <= 1`, copy into `greedy_mask`); 32 `_small_copy_kernel`; 33 DtoD 131,072 B [524,288 B] = the
noise embedding copied into the draft graph's static `input_embeds` (`decode_cuda_graph_runner.py:1592/1664`);
34 `_fused_decode_metadata_kernel`; 35-36 two 1x1x1 kernels.

**Draft graph** (132 launches; 95 under 5 us = 192 us of kernels + 58 us of node gaps per step). Per drafter layer
(22 launches): CuTe RMSNorm (or add+RMSNorm) 2.5-3.0 / conv `kernel_projection` GEMM 14.9 + reduce 1.7 / compiled
`_grouped_conv` 1.6 (`dflash.py:525`) / QKV GEMM 63 + reduce 2.0 / `_table_qk_norm_rope_kernel` 2.0 / `store_kvcache`
1.35 / `elementwise` 2.5 / FA (CuTe) fwd 13.3 + combine 2.75 / o_proj 49.6 / conv finish 1.5 / CuTe add+RMSNorm 3.0 /
conv GEMM 14 + reduce 1.75 / conv 1.6 / gate_up 328 / `act_and_mul` 1.9 / down 162.5 + reduce 2.6 / conv finish 1.6.
After layer 5: final add+RMSNorm, memset, draft LM head 1,161 (8x a rank's), then the DFlash2 selector:
`RadixTopKKernel` 57.6, `StableSortTopKByValue` 2.9, `ids.long()` 1.39 and `vals.float()` 1.43 (`dflash.py:150, 1324`),
four 1x1x1 kernels 1.1-1.4 (`mul_(output_multiplier)`, `div_`, `tanh_`, `mul_`, `dflash.py:1326-1329`),
`hidden_projection` GEMM 5.0 + reduce 2.0 (`dflash.py:1227`), 3 Triton (inductor) kernels for `_score_edges` + einsum
GEMM 2.6, philox `uniform_` 2.1 (`dflash_worker_v2.py:307`), `_selector_walk_kernel` 4.9, then 3 DtoD copies
56 B / 896 B / 448 B (`self.out`, `self.candidate_out`, `self.q_out`, `dflash_worker_v2.py:311-313`). At 4 requests two
more `elementwise_kernel` (448 blocks) 2.76 + 3.40 us: the same `[bs, 7, H]` slice made contiguous twice
(`_selector_lattice`'s `reshape(-1, H)` `dflash_worker_v2.py:241`, and `F.linear` on the strided view inside
`hidden_projection` `dflash.py:1227`).

### 1.4 TP4 kernel names, and what differs from TP1 (measured names; judge column inferred)

| part | TP1 | TP4 (rig) | judge TP8 (inferred) |
|---|---|---|---|
| verify layer, 1 req | 15 | 17: + `ncclDevKernel_AllReduce` after o_proj, + `ncclDevKernel_AllReduce` after the experts; router GEMM grid 2x1x52 (128 experts), its reduce 4x1x1 | 17-18: o_proj AR and expert AR = custom AR v2; pooler = slice GEMM (N 512) + multicast `all_gather`; unpooler = slice GEMM + `all_gather_norm_residual` instead of the FFN `norm_residual`; router [256 x 8192] |
| verify layer, 4 req | 18 | 20 (attention plan `lean8s` instead of `attn8`; same two NCCL ARs) | as above |
| prologue | 9 | 10: `_vocab_parallel_embedding_kernel` + NCCL AR instead of `indexSelectSmallIndex` | custom AR |
| epilogue | 14 | 12: no memset, no softcap kernel (deferred), LM head is the 1/4 shard | 1/8 shard |
| verify prep (eager) | 10 | 14: + HtoD 4 B, 2 x 1x1x1 kernels, DtoD 4 B | same as TP4 |
| eager tail | 37 | 46: `_softcap_row_argmax_kernel`, NCCL AllGather, argmax `reduce`, `gather`, `.long()` copy, **NCCL Broadcast** (SpecTpSync), split fc 1/4 + **NCCL AllGather** + layout `elementwise`, `_vocab_parallel_embedding_kernel` + **NCCL AllReduce** for the noise embedding | AllGather / AllReduce via custom AR / multimem; the broadcast stays NCCL |
| draft graph | 132 | 144: + NCCL AR after each drafter o_proj and down (10), + in the selector `ids + vocab_start`, 2 x (NCCL AllGather + layout `elementwise`), `torch.topk` (`gatherTopK` + `bitonicSortKVInPlace`), `gather` (`dflash.py:151-159`) | same pattern, TP8 |

TP4 verify layer, 1 request, in order (17 launches, rank 0): aux cast, QKV GEMM, split-K reduce, `lean8s_kernel`,
o_proj, **`ncclDevKernel_AllReduce_Sum_bf16_RING_LL`**, attn `norm_residual`, pooler GEMM (full width: rig fallback),
router `cutlass::Kernel2` 2x1x52, pooler reduce, pre-expert `vectorized_layer_norm`, router reduce 4x1x1,
`routing_kernel`, `moe_kernel`, **`ncclDevKernel_AllReduce_Sum_bf16_RING_LL`**, unpooler GEMM, FFN `norm_residual`.
TP4 rig durations are meaningless (four processes share the card; NCCL kernels spin), so no TP4 times are used below.

## 2. Candidates for removal or merging (no new CUDA kernel)

"Saves" = measured TP1 duration of the removed op(s) + one ~0.45 us node gap (graph) or its measured eager gap.
"Bit-identical" = every output token and every hidden state unchanged (for drafter-only items: the draft tokens).

### 2.1 Bit-identical, Python-only

| # | candidate | where | saves per step, 1 req [4 req] | bit-identical? | change |
|---|---|---|---|---|---|
| A | Write each DFlash tap straight into one packed bf16 buffer instead of `.append(stream.to(bf16))` + `torch.cat` | target epilogue pos 9 (and later-turn prefill, 2.4) | 2.6 [3.6] us; prefill ~50 us per later turn (TP1); in SP first-turn passes the per-rank `cat` of [rows/8, 40,960] bf16 (~0.25 ms per 49,152-row pass, inferred) | yes (high): `copy_` does the same fp32->bf16 RNE conversion; `cat` is a pure copy; the logits processor already accepts a packed tensor (`logits_processor.py:698-830`, `pack_aux_hidden_states` returns tensors as is) | `muse_spark.py` `_forward_layers` (`:1629-1649`): before the loop `taps = stream.new_empty((T, len(self.layers_to_capture) * H), dtype=self.operator_dtype)` when capturing; in the loop `taps[:, j*H:(j+1)*H].copy_(stream); j += 1`; return `taps` instead of the list. The SP / pipelined paths (`:1702`, `:1798`) already pack, so they take the tensor unchanged |
| B | Selector outputs written in place: `selector_walk_triton(..., tokens_out=self.out[:bs*7].view(bs,7), q_out=self.q_out[:bs])`; candidate ids converted straight into `self.candidate_out` (`candidate_out[:bs].copy_(ids.view(bs,7,16))` replacing `ids.long()` + the later copy; at TP>1 `torch.gather(..., out=)`) | draft graph tail: 3 DtoD + 1 `direct_copy` | ~4.5 us (3 launches) | yes (high): copies only; same values in the same buffers | `kernels/ops/speculative/dflash.py:297-322` (optional out tensors), `dflash_worker_v2.py:298-313`, `srt/models/dflash.py:149-150` |
| C | Skip `stage_sampling_params` when the batch is all-greedy and `greedy_mask[:bs]` is known to be all True (host flag reset whenever a non-greedy batch is staged) | eager tail pos 29-31 (clamp, `top_ks<=1`, copy) | ~8.0 [8.2] us (3 eager launches with 1.3 us gaps) | yes for greedy batches (high): greedy rows read only `greedy_mask`, never `temperatures` (`_selector_walk_kernel`, `dflash.py:1250-1252`) | `dflash_worker_v2.py:280-296` |
| D | Contiguous draft hidden slice once at bs >= 2: `pred = hs.reshape(-1, H)` (copy) then pass `pred.view(bs, 7, H)` to `build_lattice` | draft graph, 4-req pos 111 / 122 | 0 [3.9] us | yes (high): same values into the same GEMM shapes | `dflash_worker_v2.py:237-249` (`_selector_lattice`) |
| E | Fewer eager copies in the verify prep: (E1) the draft sampler writes the 7 drafted tokens straight into `draft_tokens[:, 1:]` (point `_draft_sampler.out` at that buffer, or make `draft_tokens` a view of the target graph's static `input_ids` and skip the self-copy); (E2) issue the three per-tensor 64 B graph-input copies through the existing batched `try_small_copy` launch, or alias them | eager verify prep pos 1, 5, 7, 8 | ~4.5 us per eager copy removed (1.05-1.3 us + 3.2-3.4 us gap): E1 ~4.5-9 us, E2 ~9 us | yes (high): copies only | `dflash_worker_v2.py:2810-2823`, `decode_cuda_graph_runner.py:1908-1916` (`_copy_replay_inputs`: also skip when `data_ptr` already equals the static buffer's). Medium effort: the sampler buffer is `[max_bs*7]` flat, the block buffer `[bs, 8]`; the metadata kernel (pos 6) sits between the copies, so the ordering must be checked |
| F | SpecTpSync default `rng` instead of `all` (upstream #48111; `research/intel.md:2666-2678`) | TP>1 eager tail: NCCL broadcast of `[bs, 8]` int64 | not measurable here; judge estimate 10-20 us (intel) | yes (verified in intel E15-5): `deferred_argmax` already gives identical values on every rank | `srt/environ.py:1582` `EnvStr("all")` -> `"rng"` (flags only on the judge, so the default must change in the patch) |
| G | One all-gather instead of two in the TP>1 selector: pack `vals` (fp32) and ids (exact as fp32 below 2^24; vocab 202,048) into `[N, 2K]` fp32, as `deferred_argmax` already does | TP>1 draft graph: NCCL AllGather + layout copy x2 | not measurable here; one collective + one copy per step | yes (high): the same values, rank-major order kept | `srt/models/dflash.py:149-159` (`candidate_topk`) |

Measured but **rig-only** (no gain on the judge): simulated acceptance in the tail (6 launches, ~27 us per step with
gaps) and the duplicate `stream.to(bf16)` of the last layer (epilogue pos 6/7, 1.7 us). They inflate the TP1 step by
~29 us.

### 2.2 Not bit-identical, or needs an edit to an existing kernel (for the record)

| candidate | saves (TP1) | why not in 2.1 |
|---|---|---|
| Last layer's FFN boundary through the existing JIT `norm_residual` with `self.norm` as the "next" norm (epilogue 0-8: 9 torch kernels 32 us -> 1) | ~30 us per step | the JIT kernel reduces in a different order than torch `F.rms_norm` (same class as the other 61 boundaries, but the final hidden can change in the last bit and flip a greedy near-tie) |
| Layer 0 input norm with an fp32 copy of its weight (prologue 3-8: 6 composite kernels 13.9 us -> 1 fused) | ~14 us | fused vs composite reduction order |
| QKV / pooler / router split-K reduces (1.9-2.3 us each x3 per layer; router reduce 13-17 us of queueing at TP1) | ~6 us per layer + the router chain | pinning a non-split-K cuBLAS algorithm changes the K summation order |
| Router `acc += lo` (4 req) via `addmm`-style accumulate | 1.5 + 0.45 us per layer | cuBLAS picks another algorithm with beta != 0 |
| Five `set_kv_buffer_prefix_valid_tiled` launches -> one (layer index in the grid) | ~11 us per step | Triton kernel edit |
| DFlash tap cast fused into the FFN boundary kernel (extra bf16 output) | ~1.8 us per capture layer (5 on the judge) | JIT kernel edit |
| `logits.mul_(logit_scale)` folded into `_softcap_row_argmax_kernel` (TP>1; same fp32 multiply first) | 1 graph kernel (~2 us at TP8 shard width) | Triton kernel edit; `finish_deferred_gather` would need the same |
| Selector unary transform (`float`, `mul_`, `div_`, `tanh_`, `mul_`; 5 launches) through `torch.compile` | ~7 us | inductor's division / tanh lowering is not guaranteed bit-equal; drafter-only, so it can move acceptance, never outputs |
| `output_multiplier` folded into the LM head weights | 4-13 us | 1/sqrt(32) is not a power of two |

## 3. Later-turn prefill census (TP1, 870-898 new tokens on 74-76K cached, prefill graph to 2,048 rows)

Three later turns in `tp1-c1.sqlite` (clusters 56 / 112 / 168; `prefill_layers.py`, `tp1-c1.prefill.txt`):
**wall 16.1-20.5 ms, kernels 12.2-12.7 ms.** The prefill runs as breakable graph segments with the attention eager
between them; per layer 25 launches (8 of them eager at the attention break).

Per layer, kernels by total time (sliding layer 2; mean of 3 prefills):

| kernel | launches | us per layer | graph/eager | what |
|---|---|---|---|---|
| `moe_kernel` | 1 | 1,338 | G | experts (8x a rank's routes at TP1) |
| `nvjet 256x128 coopA` | 2 | 109 | G | o_proj + unpooler |
| `nvjet 256x128 coopA 4x1` | 1 | 94 | G | pooler |
| `nvjet tss_32x64 splitK` | 2 | 68 | G | router hi / lo GEMMs (split-bf16) |
| `muse_spark_norm_residual_kernel` | 2 | 63 | G | the two boundaries |
| FA3 `cutlass::device_kernel` | 2 | 48 (full layer: 757) | e | attention + combine |
| `nvjet 128x128` | 1 | 45 | G | QKV |
| `vectorized_elementwise` | 2 | 17 | G | DFlash tap cast (14.9) + router `acc += lo` (2.7) |
| `splitKreduce` | 2 | 9.8 | G | router reduces |
| `vectorized_layer_norm` | 1 | 7.5 | G | pre-expert norm |
| `routing_kernel` | 1 | 7.2 | G | routing |
| `_qk_rms_norm_fwd_kernel` | 1 | 4.6 | G | QK norm + RoPE (prefill path) |
| 2.7 x `vectorized_elementwise`, `elementwise`, `prepare_varlen_num_blocks`, `store_kvcache` | ~5 | 11.7 | e | FA3 backend glue at the attention break |
| `norm_gate_kernel` | 1 | 3.0 | G | o-norm x gate |

Glue share per layer (everything except the experts, GEMMs and attention; 63 us of it is the two boundary
kernels, 17 us the tap cast + router add, 12 us the eager FA3 glue): ~125 us of ~1,830 us (7%) at TP1. Against the
judge's ~1.37 ms per layer (85 ms / 62) the same glue would be roughly 6-9% (inferred, H200 bandwidth; the tap cast
only on 5 of 62 layers).
Outside the layers, per prefill: ~4.1 ms before the first layer (scheduler + forward prep: 53 launches, 0.25 ms of
kernels, 3.9 ms of GPU idle; CPU-bound, launch lag 0-2 us, `prefill_dump.py`), then after the last layer the
unfused last-layer boundary (~190 us of torch kernels at 896 rows), 6 in-graph DtoD copies of [896, 8192] bf16
(~70 us: the breakable graph's output staging, `srt/model_executor/runner_backend/breakable_cuda_graph_backend.py:235`,
one per output tensor: hidden + 5 taps), the tap `cat` (50 us), the LM head on the last row, then the draft-KV
materialization (context fc 700+ us at TP1, K/V GEMM 195, norm-rope, 5 `store_kvcache`).
Prefill-relevant candidates: A (removes the 50 us `cat`, and the 5 tap staging copies become 1 of the same bytes),
the last-layer boundary (2.2, not bit-identical), and the host prep before the forward (CPU work, not glue).

## 4. Bound

Inside a verify layer nothing can be removed bit-identically without touching a kernel: of the ~21 us (1 request) /
~24 us (4 requests) of small kernels on the TP1 critical path per layer (aux cast, QKV reduce, two boundaries,
pooler reduce, pre-expert norm; the router chain is off the TP1 critical path), every one is either required
arithmetic or a cuBLAS/torch reduction whose replacement changes bits. **Per verify layer the bit-identical bound is 0
us.** Per step, candidates A-E sum to about **24-33 us at 1 request (A 2.6 + B 4.5 + C 8.0 + E 9-18) and 29-38 us
at 4 requests (+ D 3.9)**, i.e. 0.3-0.4% of the TP1 step (8.0 / 9.3 ms), about 0.2-0.3% of a judge step. F and G (TP>1 only) add
one NCCL broadcast and one all-gather per step that the rig cannot time; intel's estimate for F is 10-20 us per step,
G is probably similar. Not measurable here: the router branch's critical-path share on a judge rank (8 MB router
weight, 1/8 pooler), the judge's collective latencies, and whether the 10 us extra target-graph entry latency is
caused by the side stream. The bigger levers on the glue need kernel edits or change bits (section 2.2: ~30 us per
step from the fused last-layer boundary, ~14 us from the layer-0 norm, ~11 us from one KV-write launch, ~6 us per
layer from split-K reduces).

## 5. Files (all in `research/b99/`)

- `run_census.sh` (capture: one server under nsys, c1 + c4 windows), `run_pybt.sh` (TP1 capture meant to record
  Python backtraces at every CUDA API call; `pybt.sqlite` has CPU samples but no callchain on any CUDA API event, so
  eager call sites above are from code reading; probably `--sample` must also be given to `nsys launch`)
- `census.py` (decode step split, per-position means and gaps; `decode`, `prefill`, `graphs`, `pids`),
  `launch_lag.py` (CPU launch lag), `graph_entry_idle.py`, `branch_crit.py` (critical branch before the experts),
  `prefill_dump.py`, `prefill_layers.py`, `md_rows.py`
- traces `tp1-c1/c4`, `tp4-c1/c4` (`.nsys-rep`, `.sqlite`), outputs `*.decode.txt`, `*.json`, `*.prefill.txt`,
  server logs `tp1-server.log`, `tp4-server.log`
