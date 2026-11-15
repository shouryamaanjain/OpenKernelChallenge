# Design note: pipelining the MoE side of Marlin SP in the block-cyclic layout (Batch 39, no code)

**Context.** wt-c's block-cyclic layout: rank r holds rows [b*tp*n + r*n, b*tp*n + (r+1)*n) of every block b. P = 4
at 16,384 rows, so n = 512 and a rank's shard is 2,048 rows.

**What happens per MoE layer today (wt-c):**
1. pooler (pre-expert projection 8192 -> 4096) + pre-expert RMSNorm on the shard;
2. rank-major `sp_gather_shards` of the expert input and of the routes;
3. the expert kernel over all 16,384 rows;
4. rank-major `sp_reduce_scatter_shards`;
5. unpooler (4096 -> 8192) on the shard.

**Numbers:** E unless marked; collective times from `research/b38/nccl.md`'s curve (8 x H200 ring, Simple).

## GPU time available to hide (checked against FLOPs)
- **pooler on a 2,048-row shard:** 2,048 x 8,192 x 4,096 x 2 = 137 GFLOP, about **0.20 ms** at about 690 TFLOPS
  dense bf16 (H200 achievable). The coordinator's estimate holds.
- **unpooler:** the same 137 GFLOP, about **0.20 ms**.
- **pre-expert RMSNorm on [2048, 4096] bf16:** 16 MB read + write, about 10 us. It moves with the pooler.

**Per sub-block at P = 4 (512 rows):**
- About 0.05 ms of pooler / unpooler at full efficiency.
- A [512, 8192] x [8192, 4096] GEMM has only about 64 128x256 output tiles for 132 SMs, so expect about 0.06-0.07 ms
  each (wave-limited).
- Hence the hideable GEMM time is about **0.15 ms per side per layer**, at most.

**Collectives per layer at 16,384 rows:**

| Collective | Size | Unsplit | P = 4 (4 calls of 32 MiB at about 290 GB/s) |
|---|---|---|---|
| expert-input all-gather | [16384, 4096] bf16 = 128 MiB | 0.345 ms | 4 x 0.101 = 0.405 ms |
| expert-output reduce-scatter | 128 MiB | 0.345 ms | 0.405 ms |
| routes all-gather | [16384, 16] int32 = 1 MiB | about 0.02-0.03 ms (latency) | - |

## The three pieces
**1. Pooler + norm on sub-blocks feeding sub-all-gathers of the expert input.**
- **What:** for b in 0..P-1 on the main stream, pooler + norm on shard rows [b*n, (b+1)*n). Event. Side stream: an
  all-gather of that sub-block into `expert_input[b*tp*n:(b+1)*tp*n]`.
  - In block-cyclic order that range is tokens [b*tp*n, (b+1)*tp*n) in sequence order. **So the expert kernel sees
    exactly patch-N's row order again**, and its outputs are bit-identical to patch-N's for identical inputs.
  - The same GEMM-then-collective shape as o_proj.
- **Moves out of the captured segment** (when SP forwards are graph-captured, i.e. default prefill graphs): the pooler
  GEMM and the pre-expert norm, from the captured body into the eager break that today holds only the expert-input
  all-gather (`_eager_all_gather_into` via `sp_exit_gather`). Four GEMM + four norm launches become eager.
- In the candidate's configuration (graphs <= 2,048 rows, below SP's 4,096) every SP forward is eager already;
  nothing moves.
- **Time:** unsplit 0.20 + 0.345 = 0.545 ms. P = 4: first pooler (about 0.06), then the four sub-all-gathers back to
  back (0.405), the other three poolers hidden under them: about **0.47 ms**.
- **Saving about 0.075 ms** (E): the hidden pooler time, minus the efficiency lost to 32 MiB calls (0.06 ms).

**2. The routes.**
- **The order problem:** the expert kernel needs the routes in the same order as the gathered expert input, now
  sequence order. A plain rank-major all-gather of block-cyclic shards is a permutation of that.
- **Option A (proposed):**
  - Keep one routes all-gather (1 MiB, about 0.02-0.03 ms), issued first on the side stream.
  - The routes come from the router, which runs before the pooler, so it overlaps the first pooler GEMM.
  - Then one `index_select` with the static block-cyclic -> sequence permutation (a function of the padded row count,
    like `_sp_parts`): 1 MiB, about 5 us.
  - No extra NCCL calls.
- **Option B:**
  - Pack the 64 B of routes per row as 32 extra bf16 columns of the expert-input sub-block, so they ride the same
    sub-all-gathers: zero extra calls and no permutation.
  - But the expert kernel would have to read x with a 4,128-column row stride and the routes as strided views. That
    is a kernel change (TMA / stage descriptors).
  - Not worth it for about 25 us.
- **Option C:** P route sub-gathers into natural ranges: +3 calls of tiny size (about 15-20 us each, mostly hidden).
  Simpler than A, slightly more NCCL calls.

**3. Expert reduce-scatter in sub-blocks feeding the unpooler.**
- **What:**
  - The expert kernel writes its [16384, 4096] output in sequence order.
  - Sub-block b = rows [b*tp*n, (b+1)*tp*n) is contiguous. Its sub-reduce-scatter hands rank r its n rows of block b,
    i.e. shard rows [b*n, (b+1)*n).
  - The unpooler GEMM on those rows overlaps the next sub-reduce-scatter. The same collective-then-GEMM shape as qkv.
- **No overlap with the expert kernel itself:**
  - The persistent kernel completes rows in an order set by its expert schedule, not by token block.
  - So the first sub-reduce-scatter can only start when the whole kernel ends.
  - A "row block done" signal from the kernel would be a kernel change. It would only pay if the kernel's tail were
    long, and it is not (Batch 31's timeline).
- **Moves out of the captured segment:** the unpooler GEMM (and the FFN-boundary norm that follows, if it is fused
  with the unpooler's gather: `all_gather_norm_residual` is the decode path; the SP path keeps the plain boundary)
  into the eager break that today holds only the reduce-scatter.
- **Time:** unsplit 0.345 + 0.20 = 0.545 ms. P = 4: four sub-reduce-scatters back to back (0.405), the last unpooler
  sub-GEMM (0.06) after them: about **0.47 ms**.
- **Saving about 0.075 ms.**

## Net at P = 4
| | Per layer | Per 16K chunk (62 layers) |
|---|---|---|
| Pooler side | -0.075 ms | |
| Unpooler side | -0.075 ms | |
| Routes (option A) | 0 | |
| **Total** | **about -0.15 ms** (range -0.10..-0.18 with GEMM contention at 1.0-1.4x) | **-6..-11 ms, -1.0..-1.7% of the 0.637 s chunk** |

- That is about **+0.6..+1.1% score** through Batch 37's chunk sensitivity.
- **Extra NCCL calls:** +3 per side per layer = +6 per layer, +372 per chunk. Their per-call fixed cost is already in
  the 32 MiB busbw (290 against 350 GB/s).
- **P = 2 instead** (64 MiB calls at about 320 GB/s, 0.184 ms each):
  - each side about 0.10 + 2 x 0.184 = 0.47 ms, the same saving;
  - half the extra calls;
  - 1,024-row sub-GEMMs (128 tiles) that fill the device.
  - **But P_moe must equal the layout's P to keep sequence order.** One all-gather over two block-cyclic blocks
    returns them rank-major within the pair, not in token order.
  - So with wt-c's P_layout = 4 the MoE pipeline uses 4 calls per side.
  - Fewer calls would need either the layout at P = 2 (Batch 38's model: about a third less attention-side saving),
    or accepting rank-major order within each block pair. The latter gives up "patch-N's row order" for the expert
    kernel and needs the permutation-invariance test (b38 `design.md` U3), with the routes permuted to match.
- **Contention:** these GEMMs are short and the collectives dominate, so NCCL's CTAs cost less here than on the qkv
  side. The risk is the reverse: the 512-row sub-GEMMs do not fill the device even alone.

## What would have to change in wt-c (E, by reading `_forward_sp_experts_gathered` and the MoE block)
1. `MuseSpark1xMoE`'s SP path splits "pooler + norm -> gather" into a pipelined helper next to `_gather_matmul_into`.
   - The helper takes a per-sub-block producer callable, `pooler_and_norm(rows) -> [n, 4096]`, so `layernorm_sp`
     stays model-agnostic.
   - It writes into a preallocated [padded, 4096] expert-input tensor.
2. Routes: one rank-major all-gather + the static permutation (a cached index tensor per padded row count), or P
   sub-gathers.
3. "Reduce-scatter -> unpooler" becomes a pipelined helper next to `_matmul_reduce_scatter_into`, with a consumer
   callable `unpool(rows_view)` writing into the preallocated shard output.
4. Both helpers go through `eager_on_graph` wrappers, with the pooler / unpooler weights passed as module arguments
   (weak references do not apply to parameters).
5. The rebalancer's recorder (`_record_expert_load(topk_ids)`) reads the gathered ids: unchanged (counts).

**Tests (rig, multi-rank on one GPU):**
- expert input and routes after the pipelined gather bit-identical to patch-N's gathered tensors (sequence order);
- MoE layer output bit-identical to the unsplit block-cyclic path under ring reduce-scatter;
- graph capture at a >= 8,192-row bucket.
