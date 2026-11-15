# Batch 51 job 3: what is left after R + S2 + U, and what can attack it

**Labels:**
- V = source / config;
- M = measured (recorded routing, CPU; your bench);
- E = estimate.

**Model dims (V, rig config):** hidden 8,192; 64 query heads x 128; 8 KV heads x 128; expert hidden 4,096; 62 layers
(60 MoE).

## Per-layer budget of a 16,384-row chunk on the judge under U (slowest rank; E)
Calibration:
- the Nov 15 chunk is 0.637 s (10.3 ms per layer);
- minus R's -0.4 ms, S2's lending x0.83 on the expert stage, and U's o_proj change.

| Component | ms per layer | Share | Basis |
|---|---|---|---|
| Expert stage (persistent NVFP4 kernel, with lending) | **3.7-4.1** | 44-47% | bench slowest rank about 4.3-5.0 ms at 16K (H100), x0.83 lending, H200 x0.9-1.0 |
| Attention kernel (FA3; full + sliding-2,048 layers, about 37K average context) | **1.6** | 19% | Batch 36: about 0.10 s per chunk |
| Dense GEMMs: qkv 0.53, o_proj 0.42, pre-expert proj 0.21, FFN tail 0.21, router 0.05 | **1.4** | 16% | FLOPs at about 650 TFLOPS bf16: qkv 2 x 16,384 x 8,192 x 1,280 = 344 GF; o_proj 275 GF; pre-expert / tail 137 GF each on the shard |
| MoE expert-input all-gather + output reduce-scatter (128 MiB each) | **0.70** | 8% | 0.35 + 0.35 |
| Glue: norms, RoPE, KV store, residual gates, routing top-k, bincount + plan bubble, masks | **0.5-0.6** | 6-7% | E |
| qkv all-gather (256 MiB), exposed part after R's pipelining | **about 0.45** | 5% | 0.67 - about 0.2 hidden (E) |
| o_proj all-to-all + 2 layout copies (U) | **0.13** | 1.5% | Batch 50 |
| **Total** | **about 8.5-8.9** | | about 0.53-0.55 s per chunk (-14..-17% vs Nov 15) |

## Ranked by size, and by whether anything known attacks it
| Rank | Item | Size (ms per layer) | Known lever | Gain if it works (E) | Status / risk |
|---|---|---|---|---|---|
| 1 | Expert stage | 3.7-4.1 | (i) lending constants (1400 / 1024, 6, 256): -2.3% of expert time (model T1) / about 0 (T2); (ii) single-call lending: -0.008..-0.017 of the slowest rank; (iii) floor 5,120 (later-turn batches) | +0.5..+1% (i); +0.25..+0.5% (ii); +0.35% at 32 users (iii) | (i) and (iii) are constants; (ii) needs about 30 kernel lines + 4 tensor maps (Batch 47) |
| 2 | MoE all-gather + reduce-scatter | 0.70 | **(a) row-sparse dispatch / combine** (below), or CE overlap with per-launch waits (Batch 49; the split call is closed by your measurement) | (a) **+1.5..+1.9%**; CE: +1.5..+3.3% for both sides (needs launcher work) | (a) moderate-high build, NCCL-only, no kernel change |
| 3 | Attention kernel | 1.6 | none: 600-622 / 440-447 TFLOPS on H100 is at the head-dim cap (Batch 41) | about 0 | none |
| 4 | Dense GEMMs | 1.4 | none lossless (FP8 is a precision change) | 0 | none |
| 5 | Glue | 0.5-0.6 | profile first. Prefill-side norm + residual + gate fusions; the bincount sync bubble (about 0.1 ms) | +0.3..+0.8% | needs one prefill profile on the rig |
| 6 | qkv all-gather exposed | about 0.45 | CE pipelining of the attention side (Batch 48 step 3); narrowing (b) is infeasible | +2..+4% (speculative; also removes the GEMM-under-NCCL slowdown) | high work |
| 7 | o_proj all-to-all | 0.13 | none needed | | |
| 8 | First-chunk NCCL communicator init (outside the per-layer budget) | 0.3-2 s once per run | warm-up at load (U does it by side effect) | TTFT first -0.3..-2 s at every load | 6 lines; confirm with U's result (decision kit U2) |

## (a) Row-sparse MoE dispatch and combine: only the rows a rank's experts touch (M + E)
**The measurement** (`touched_rows.py` + log; 200,000 tokens x 60 layers from each of 3 recordings; expert e on rank
e // 32):
- A token's 8 routes touch **E|D| = 5.28-5.29 distinct ranks** of 8. Uniform routing would give 5.25, so routing is
  not rank-local.
- P(|D| = 3 / 4 / 5 / 6 / 7) = 0.017 / 0.16 / 0.42 / 0.33 / 0.07.
- Per-layer E|D| ranges 5.06-5.55.

**Consequence:**
- Today's gathered path sends every row to all 7 peers, and reduce-scatters every row's partial from all 8 ranks.
- A row-sparse path sends a row only to the ranks in D (except its owner), and returns only those partials. Rows
  without a route to a rank contribute exactly zero, so it is lossless.
- **Bytes: 66.1% of today**, on both the input and output side.
- **Saving:** 0.34 x 0.70 = **-0.24 ms per MoE layer**, x 60 = -14 ms per 16K chunk (about -2.7%).
- Less overheads (compaction gather, owner-side sum of up to 8 contributions per row, index build): about 0.03-0.05
  ms.
- **Net +1.5..+1.9% tok/s at 32 users (E).**
- The expert kernel also runs on the compacted rows (66% of T), which trims its full-T combine walk. Small and
  extra.

**Mechanics:**
- **Every rank already knows every row's routes:** the routes all-gather runs before the experts. Each rank can build
  "rows I need from peer p" and "rows peer p needs from me" locally, with no extra exchange.
- **Split sizes for a variable `all_to_all_single` must be host-known.** Lending already reads per-layer counts back
  (bincount + `.cpu()`). Extend that one readback with the [8 x 8] row-count matrix: no new sync.
- **Transport:** torch `all_to_all_single` with split lists, i.e. NCCL point-to-point (Batch 45). Per-peer messages
  are about 10-12 MiB; 7 peers run concurrently on 14-28 channels, close to NVLink rate.
- **Owner side:** sum the received partials for its shard rows. A fixed rank order in fp32, rounded once: not
  bit-identical to NCCL's ring order, the same class of difference as today's block-cyclic change.
- **Lending:** a borrower is added to D for the rows it took over. The donor stays in D only if it keeps other routes
  of that row.
- **Combinable** with CE later (fewer bytes to hide). Not combinable with today's gathered call without the
  compaction.

**Risk:**
- A new dispatch path for the Marlin SP experts. The non-Marlin SP path already has an A2A dispatcher (FlashInfer;
  `enable_sp_prefill_a2a`).
- Moderate-high build (index plans, two variable all-to-alls, compaction and sum kernels); NCCL-only.
- Testable on the rig for exactness against the gathered path (summation-order differences only).

## (b) The qkv gather: is anything gathered twice per layer? No (V)
**An SP layer's collectives:**
- qkv all-gather of the post-norm hidden shard [rows, 8,192] (`_gather_matmul_into`);
- the o_proj exchange (U: all-to-all of [rows, 1,024]);
- the routes all-gather (small);
- the expert-input all-gather of the pre-expert-projected, normed shard [rows, 4,096];
- the expert reduce-scatter.
- The pre-expert projection runs on the shard (no gather). The next layer gathers its own post-norm hidden.
- **Each gathered quantity is distinct.**

**Narrowing options:**
- **Ulysses-style head all-to-all:** full qkv weights per rank, +10.4 GB on top of U's +8.3. Over the memory gate
  even at `mem-fraction-static` 0.85. Infeasible.
- **Sequence-parallel attention** (local q for all heads, all-gather only k and v, 64 MiB instead of 256 MiB):
  - full q weights (+7.3 GB net);
  - every rank would need all KV heads of the cached prefix (the KV cache is head-sharded): an 80K-token prefix is
    about 160 MB per layer to gather. Worse.
  - Infeasible.
- **Lower-precision gather (FP8 hidden):** not lossless. Excluded.
- So the qkv gather is irreducible in bytes. Only overlap (CE, step 3 of Batch 48) remains.

## (c) The 1- and 4-user loads (about 39% of the score weight: 0.12 + 0.27)
**Where they stand after U (E):**
- **First turns are 16K-row SP chunks at every load,** so pipelining, lending and B2 all apply.
  - Chunk time -14..-17%: 1-user TTFT first 4.27 s -> about 3.6-3.7 s; 4-user 9.92 s -> about 8.3-8.5 s.
- **Decode** (1 user: p50 385 tok/s at acceptance 4.2, so about 92 verify cycles per second, about 10.9 ms per cycle):
  only F1 (R) touches it, at about -0.25 ms per cycle (-2.3%).
- **Non-decode share of the e2e time:** 1 - e2e / decode-p50 = 37% at 1 user, 47% at 4 users.
- **Expected:** 1-user +3.5..+4.5%, 4-user +4..+6% (E). That is the x1.03 / x1.04 row of the decision kit's score
  table: about +0.04 score on top of the 32-user gain.

**Below 4,096 rows** (later-turn prefills of about 750-3,000 tokens at 1 / 4 users; every decode step):
- **None of these mechanisms applies.** SP (and so lending and B2) is off below 4,096 rows. Batch 36 found
  lowering the SP threshold risky at 16 users (fitted fixed cost of SP batches).
- **What remains there is decode-cycle latency:**
  - the verify graph's latency-bound collectives (about 250 per cycle at bs 1, est. 2-3.7 ms of about 11; Batch 4
    E4-1);
  - decode glue: fused all-reduce + norm, +0.5..+0.65% (Batch 40).
- B2's full o_proj does not help decode: an all-gather of the attention outputs replaces an all-reduce of the same
  latency class.
