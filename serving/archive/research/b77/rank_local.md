# Batch 77 job D: rank-local prefill at 16-32 users (go / no-go)

**Labels:** R = read in snap-X13 (paths under `snap-X13/python/sglang/srt` unless marked); M = measured earlier
(file named); E = estimate / inference; P = published figure.

**Sources:** two helper reads (scheduler / bookkeeping; per-rank forward), spot-checked; my own memory, transport and
probe sections.

## Verdict: NO-GO for Nov 19 / 20

No single piece is impossible. Five independent pieces each need new, risky code, and the speed can be seen only on the
judge.

**What breaks or is missing:**
1. **Memory: your design (waves of 9-18 chunks with a full layer resident) needs about 15-23 GB per GPU**, with the
   DFlash taps offloaded to host memory (+1.07 GB per chunk if they stay on the GPU). The Nov 18 /
   19 configurations leave about **0.8 GB** under the +2 GB rule (the rule picks over stock ≤ +1.2 GB).
   - Giving up every replica row (6.3 GB) and trimming the pool still allows only about 4 chunks per wave. At 4 the
     per-layer pull is 9-20% of compute.
   - A streaming form (section 0, B) fits in about +3.5..+5.5 GB, but only by dropping replica rows. It also needs
     ~120-250 GB/s of copy-engine pull overlapped with compute, a figure nobody has measured.
2. **SWA pool:** today only one request is mid-prefill at a time (`chunked_req`). Rank-local puts 8 prompts in flight.
   - A mid-prefill request holds SWA for its whole prefilled prompt: Muse's environment default
     `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=False`, and extends are not window-trimmed on a prefix-sharing
     cache (`schedule_batch.py:4105-4122`).
   - 8 × 74K = 593K tokens, against ~435K SWA slots at a 2.9M pool and ratio 0.15.
   - The way out is to free out-of-window slots during extend (the existing option, untested here) or to extend the
     tail-only SWA allocator, which today needs page size > 1 and batch size 1 (`mem_cache/allocator/swa.py:356-428`).
     Either is a cache-layer change in the area where the Nov 12 retract / abort failures came from.
3. **DFlash:** the draft model is TP8 with **1 draft KV head per rank** (`models/dflash.py:224-235`;
   `speculative/draft_parallel.py:58-62`).
   - Today every rank gathers the 5 taps for all tokens: 80 KB per token, 1.34 GB per 16K chunk
     (`models/muse_spark.py:1597-1607`).
   - Rank-local needs the owner GPU to compute all 8 draft KV heads for its tokens (full `fc` 671 MB plus all
     ranks' draft K / V rows 147 MB), scatter them, and have the worker skip its full-batch draft write
     (`speculative/dflash_worker_v2.py:2375-2413`).
4. **KV delivery and ordering:** each GPU writes the other ranks' K / V head slices, and the draft heads, into their
   pools at the agreed slots. A completion fence is needed before `process_batch_result_prefill` (radix checkpoint,
   host-tier write-through, `managers/cache_controller.py:893-900`) and before the next decode. That means IPC maps of
   every peer's KV pools (new). The precedent is PD-multiplexing's event all-reduce
   (`multiplex/multiplexing_mixin.py:199-210`).
5. **Patch budget:** X13 is 377,334 B of the 400,000 limit, so ~22.7 KB is left. This is the scheduler wave mode, the
   model's rank-owned-rows mode, the IPC maps (QKV, KV pools, draft weights), the KV push and fence, the DFlash path,
   the SWA change and the BF16-layer fallback. **E: 25-45 KB.** It would need cuts elsewhere, for example the 25 KB EPLB
   removal.

**Speed:**
- The rig (4 ranks on one H100) can test numerics and bookkeeping, but not the speed. Rank-local's gain is parallel
  compute plus NVLink pulls, and both are absent on one GPU, where ranks time-share the SMs.
- The first speed number would come from a judge check.
- The ceiling is x0.78-0.86 of first-turn prefill at 16 / 32 users, about +7% score by your estimate. What eats into it:
  - the pull or its interference, 2-20%;
  - load imbalance across GPUs (whole prompts cannot be split without a cross-GPU prefix dependency), 5-15%;
  - the BF16 layers 0 / 61 (cannot be pulled: 22.5 GB per layer), a ~4% sandwich on the gathered-experts path.

**Odds (E):** to have it correct, inside +2 GB, under the patch cap, and faster on the judge:
- by the Nov 19 run: **< 5%**;
- by the last run (Nov 20): **~5-10%**.

At +7% if it lands, the expected value is under +0.7%, against several days of work taken from the
X13 / o_proj / T plan.

**The better-shaped variant, for the record** (the forward helper's byte count, E):
- **Rank-local attention + the existing gathered experts.** Attention weights are cheap to pull (QKV 37.7 MB per rank
  per layer; o_proj nothing with the replicated o_proj). Expert weights are not: the gathered expert path moves ~14 KB
  per token per layer against 6.3 GB of banks, a break-even near 450K tokens per wave.
- It removes the attention-side exchanges (the 268 MB input all-gather per chunk-layer, plus the o_proj RS or
  all-to-all).
- It feeds the experts 8 chunks per call, for fuller passes and lower imbalance across 8 different prompts.
- **Gain (E):** about x0.85-0.92 per chunk-layer.
- **Memory:** about 1-3 GB.
- It shares problems 2-5 above, so it is also not a Nov 19 / 20 item.

## 0. Two forms of the idea

**(A) Waves (your design).**
- Per layer: pull the 7 peer shards (**6.7 GB**; 6.6 with the replicated o_proj), then run all n chunks queued on this
  GPU.
- n chunks' state stays between layers.
- Every member's first token comes at the wave's end.

**(B) Streaming (n = 1 per GPU per scheduler iteration).**
- Each GPU takes one chunk of its own prompt through all 62 layers, ~62 × 57 ms ≈ 3.5 s, pulling peer shards as it
  goes through a rolling buffer of expert banks.
- Pull rate ≈ 6.7 GB per 57 ms of compute ≈ **118 GB/s** if banks start during the previous attention phase (~4 banks
  buffered), or ~250 GB/s if they are pulled only during the expert phase (2 banks: 906 MB per 3.6-ms share).
- Memory is small, but a prompt continuing across iterations needs its full-head prefix K / V on full-attention
  layers: up to 2.4 GB at 74K in fp8, or re-pulled from the owners at ~130 MB per full layer.

**TTFT (E):**
- **SP** finishes the 32 first turns at k / 32 of the rung's prefill time T.
- **B** finishes them in four groups of 8, at ~0.2 / 0.4 / 0.6 / 0.8 T: mean about the same, p10 ~2x later.
- **A** finishes all at ~0.8 T: mean worse unless the speed-up exceeds ~1.78x on an 8-prompt wave (scheduler
  helper), and p10 5-8x later.
- **Gate:** first-turn TTFT ≤ 2x stock at each load. B is safe; A depends on which percentile the gate reads.

## 1. Scheduler and bookkeeping (R, helper; spot-checked)

**Agreement exists today.**
- Rank 0 broadcasts requests and timeout aborts (`managers/scheduler_components/request_receiver.py:83-161`;
  `scheduler.py:2196-2202`, which notes "otherwise the extend-vs-decode decision splits and the collectives hang").
- Every rank runs the same deterministic `get_next_batch_to_run` / `PrefillAdder`.
- Pool sizes are MIN-reduced at startup (`mem_cache/kv_cache_configurator.py:3003`).
- `@rank_consensus` checks radix match / insert / evict and the allocator's eviction.
- Host-tier acks are MIN all-reduced at every iteration's top (`unified_radix_cache.py:3412-3470, 3651-3683`;
  `scheduler.py:3878-3898`).

**Every rank already allocates KV slots for every request in the batch:** `req_to_token` rows, token slots, the SWA
mapping, and draft KV in the same index space (`mem_cache/allocation.py:374-488`; `dflash_worker_v2.py:671-683`).
**So "globally agreed slots" is today's behaviour.**

**The per-rank assignment needs no protocol:** any pure function of the admitted list, for example LPT on extend length
with an index tie-break. It can be computed inside the model from `forward_batch.extend_seq_lens_cpu`.

**Where the multi-chunk forward lives: copy SP.**
- One ScheduleBatch / ForwardBatch holds the whole wave, identical on every rank. The model partitions rows by rank,
  and `out_cache_loc` is flat in request order, so a rank slices its own requests.
- Every rank still runs result processing over all requests, and the `DFLASH_TARGET` broadcast needs equal shapes
  (`spec_tp_sync.py:135-138`). So the last-token hidden of each request (bs × 8,192) is all-gathered before the
  vocab-parallel lm_head.
- There is no ModelWorkerBatch in this tree. SP itself has no scheduler hooks (grep finds `layernorm_sp` only in the
  model), which is the template.

**What has to change:**
- **Admission:** one `chunked_req` at a time today (`scheduler.py:4176-4184, 4324-4348`). A wave needs:
  - whole, cold prompts (prefix length 0 after matching);
  - a per-rank token budget;
  - exclusion with `chunked_req`.

  Over-admission is fatal: allocation failures raise (`allocation.py:237-246, 343-348`).
- **TTFT** is committed in `process_batch_result_prefill` (`batch_result_processor.py:351-365, 502-504`). One iteration
  per wave means first tokens at the wave's end.
- **Decode:** prefill always preempts decode (`scheduler.py:3992-3994`), so a wave stalls running decodes for its whole
  length. That is acceptable in the 32-user first wave, where nothing decodes yet; elsewhere it costs per-user speed.
- **Abort / timeout / retract:**
  - **Single-iteration wave:** today's semantics hold (`_collect_inflight_batches` 5665-5673, `to_finish`).
  - **Multi-iteration waves (B, or A interleaved with decode):** these need pdmux-style persistent state. That means
    registration with the in-flight collection, teardown waiting like `_pending_chunked_abort_req` (3778-3828), and
    `is_fully_idle` / pause / flush. **Muse has no `forward_split_prefill`.**
- **Latent divergence sources:** session reaping by wall clock (`session_controller.py:463-487`, unused by the judge's
  client as far as we know), the `random` policy (default fcfs), the prefill delayer (off).
- **Open question:** whether the judge's first turns share a system-prompt prefix. If they do, "cold" prompts have
  prefix hits and need that prefix's full-head K / V.

## 2. The forward: what exists per rank (R, helper; spot-checked)

**Replicated, no pull and no per-rank loop:** the router (fp32 [256, 8,192]), pooler / unpooler (full `nn.Linear`),
every norm and residual boundary, FusedQKNorm / RoPE (weightless), FusedRMSNormGate. All are reusable as is.

**Thin wrappers over existing calls:**

| Piece | How rank r's share runs |
|---|---|
| QKV, column-parallel [q 1,024 \| k 128 \| v 128 \| gate 1,024] × 8,192 per rank | `bf16_gemm_dispatch(x, pulled_w_r)`, or one GEMM on the 8 slices concatenated. `ColumnParallelLinear.forward` all-gathers when `sp_active`, so a "rank-owned rows" mode flag separate from `sp_active` is needed |
| Prefill attention | FA3 `forward_extend` writes the chunk's K / V into the local paged fp8 pool, then reads prefix and chunk from it (`layers/attention/flashattention_backend.py:1535-1549, 1789-1805`). The pool holds only this rank's 2 KV heads. **Wrapper:** write the other heads' K / V (fp8, same store routine) into a scratch buffer with its own page table, then call `flash_attn_with_kvcache` directly. GQA is global (q head h → kv head h // 8), so one call with q [M, 128, 64] against a 16-head scratch covers all 8 shares |
| o_proj | Replicated mode: one `torch.mm` of the concatenated head outputs × the full weight, i.e. exactly what `_all_to_all_matmul_into` computes per row (`layernorm_sp.py:310-349`; `muse_spark.py:587-588, 1940-1951`). Without the replicated mode: 7 pulled slices and a local sum |
| Experts | `muse_spark_nvfp4_experts(..., w13 = peer bank r, w2 = ..., scales = *_scale_all[32r : 32r+32], local_start = 32r)`. **Lending does not call it that way:** it copies lent experts into scratch slots with `local_start=0` (`layers/muse_spark/muse_spark_expert_lending.py:248-300`). The API accepts it, but nothing in the tree exercises it. Then a fixed-order sum of the 8 partials (new) |

**Numerics (R):** the only NCCL arithmetic on the SP path is the two reduce-scatters (o_proj partial unless
replicated, expert output), done as bf16 hop-by-hop ring sums. The channel count, and with it each token's order,
follows the message size (`arg_groups/attention_hook.py:686-692`).
- So **"within rounding"** is the target, the same class lending and o_proj already live in.
- An fp32 local sum of the 8 partials is at least as precise.
- Near-tie top-8 flips amplify across layers, so the agreement check needs real weights (the `-real` rig variants).

**The two BF16 layers (0, 61):** 32 experts × 100.7 MB per rank (Triton `fused_experts`;
`layers/muse_spark/muse_spark_bf16_moe.py:131-146, 191-195`). Pulling is out (22.5 GB per layer). Run their MoE
through `_forward_sp_experts_gathered` on rank-owned rows (it does not care which rows a shard holds, but needs equal
padded counts), with attention rank-local.

**Pull bytes per NVFP4 layer (R shapes):**
- Bank 906.0 MB (w13 [32, 512, 32, 1,152] + w2 [32, 256, 32, 1,152], block scales inside the granules).
- QKV slice 37.7 MB; o_proj slice 16.8 MB (0 when replicated).
- So 960.5 MB per source rank: **6.72 GB per GPU per layer** (6.61 replicated), about 403 GB per GPU per 60-layer
  pass.

## 3. Memory against the rule

**Budget (R, `b75/nov18_tree.md`):** over stock ≤ +1.2 GB by rule, so **~0.8 GB of slack**. More can only come from:
- replica rows: 1.58 GB each; R = 4 → 2 frees 3.2 GB;
- the pool above the 2.75M working set: 0.15-0.85M tokens = 1.3-7.2 GB, depending on the day's fraction;
- the replicated o_proj: 8.3 GB, but rank-local needs the full o_proj anyway.

**Beyond today, per GPU (E):**

| Item | A (n chunks per wave) | B (streaming) |
|---|---|---|
| Pulled weights | 6.7 GB (a full layer; prefetching the next layer +6.7 GB, out of reach; r-major order lets one bank roll: +0.9 GB) | 2-4 banks (1.8-3.6 GB) + attention slices 0.26 GB |
| Hidden state between layers (fp32 residual stream + bf16 attention input: 48 KB per token) | n × 0.8 GB: **7.1 GB at 9, 14 GB at 18** | 0.8 GB |
| Expert partials (fixed-order sum, chunk-major inner loop) | 0.27-0.54 GB | 0.27-0.54 GB |
| DFlash taps until layer 59 | n × 1.07 GB, or ~0 offloaded to pinned host memory (~0.3 GB/s D2H; reload 20-40 ms per chunk), or a folded `fc` accumulator n × 0.27-0.54 GB | 1.34 GB = SP's own per-chunk taps gather, so not new |
| Full-head prefix K / V, full-attention layers | per layer only, ~0.15 GB per 74K prompt | up to 2.4 GB per in-flight 74K prompt, or ~0.13 GB re-pulled per full layer |
| Draft weights (`fc` + all draft K / V rows) | 0.82 GB resident, or pulled | same |
| Freed: SP all-gather buffers | −0.4 GB | −0.4 GB |
| **Net** | **n = 4: ~11 GB; n = 9: ~15 GB; n = 18: ~23 GB** (taps offloaded) | **~+3.5..+5.5 GB** (prefix re-pulled; +2.4 GB if kept) |

**Verdict on memory:**
- A does not fit at any n worth having.
- B fits only with R = 4 → 2 (or 0) and a trimmed pool.

## 4. Transport (P / E; nothing measured on H100 / H200 HGX by us)

**Links and published rates:**
- NVLink 4 is 18 links, 450 GB/s per direction per GPU; the H200 is the same.
- Per-pair P2P unidirectional on an 8-GPU NVLink system: **362-375 GB/s** (p2pBandwidthLatencyTest; `b45/transport.md`
  §3).
- nccl-tests all-gather on 8x H100: ~360 GB/s busbw from 128 MB up (intel batch 19).
- The rig's "peer" copy is a same-device SM kernel (51 us per 28.3 MB, M): not informative.

**All 8 GPUs pulling 6.7 GB while serving 6.7 GB** is an all-gather of 0.96 GB shards over a non-blocking switch:

| Case | Ingress per GPU | 6.7 GB per layer |
|---|---|---|
| Copy engines, 7 peer streams | 300-370 GB/s | **18-22 ms** |
| NCCL all_gather (16-32 CTAs of SM time) | ~360 GB/s | ~19 ms |
| Pessimistic (copy-engine contention, both directions, power) | 150-200 GB/s | 34-45 ms |

**Pull per layer: 18-45 ms, central ~23 ms, well under 100 ms.**
- **HBM:** 13.4 GB per layer per GPU (write the pull, read for peers) ≈ 3 ms at 4.8 TB/s.
- **Power:** under the 700 W cap the stage replica lost ~10% of SM clock going from L2-resident to DRAM-streamed
  weights (M, `rig/stage_b`). So in B, ~120-250 GB/s of extra HBM and NVLink traffic beside the expert kernel should be
  budgeted at a 0-10% compute slowdown (E).
- **K / V to owners:** ~29 MB per chunk-layer (fp8, 14 of 16 heads), plus draft heads. Small.

## 5. Startup probe (design only; nothing ships without the user's OK)

**Where:** after weights load and lending's IPC peer tables are mapped (views of every peer's expert bank), before KV
sizing. The destination is the first 1-2 GB of the not-yet-used KV pool storage, or a temporary freed with
`torch.cuda.empty_cache()` before sizing, so there is no extra peak.

**Measurements** (CUDA events, 1 warm-up + 3 reps, medians all-gathered to TP0, ~12 lines from TP0):
1. **Pairs:** every rank copies 1 GiB from (r + 1) % 8, then from (r + 4) % 8.
2. **All-pull:** every rank copies 7 × 146 MB from all 7 peers on 7 streams, all ranks together.
3. **Pull under load:** pattern 2 while the expert kernel runs a synthetic 16K-row call on its own bank. Log the
   call's time alone against with the pull, and the pull rate.
4. **SP collectives at real sizes** (eager NCCL, the SP communicator):
   - all_gather [2,048 → 16,384] × 8,192 bf16;
   - reduce_scatter the inverse;
   - the same at 4,096 wide;
   - all_reduce [16,384, 8,192];
   - all_to_all_single 256 MiB.

   Log ms and busbw.

**Cost:**
- Transfers: 3 × 4 GiB per rank at ≥ 150 GB/s ≈ 0.1 s.
- Collectives: ~0.1 s.
- 4 synthetic expert calls.
- **Under 1-2 s of startup.**

**Example lines:**
```
probe: pull pair 1.00GiB r<-r+1 med 2.9 ms (370 GB/s) ranks min/max 352/381
probe: pull all-7 1.00GiB per rank med 3.4 ms (316 GB/s ingress)
probe: pull all-7 under expert call: 251 GB/s; call 3.62 -> 3.71 ms (x1.025)
probe: ag 8192w 16384 rows 1.21 ms busbw 362 | rs ... | ar ... | a2a ...
```

**Use:** with rank-local off the table for this track, items 1-3 would only inform a post-track design. Item 4 (the
SP collectives' real times on the judge) is the only part that could inform a Nov 19 / 20 decision: the o_proj and
multicast questions.

## 6. If it were built later: pieces and test order (no new kernels needed)

**Pieces:**
1. A pure assignment function.
2. Wave admission in `PrefillAdder` (whole cold prompts, per-rank budget, exclusive with `chunked_req`).
3. A model mode "rank-owned rows", separate from `sp_active`.
4. QKV on pulled slices plus FA3 on scratch K / V.
5. The expert call with a peer bank at `local_start = 32r` and a fixed-order partial sum.
6. IPC maps of QKV slices, KV pools and draft weights (lending's `prepare` pattern; it rejects VMM allocations,
   `muse_spark_expert_lending.py:196-200`).
7. The K / V and draft-K / V push plus a completion fence.
8. The DFlash worker's wave path.
9. SWA out-of-window freeing during extend.
10. BF16 layers on gathered experts.
11. The last-token hidden all-gather.

**Rig order** (4 ranks; numerics like the o_proj / lending pairs, within rounding):
1. One layer, one chunk: rank-local against SP outputs on `-real` weights.
2. Multi-chunk prompt: chunk 2 reading chunk 1's full-head prefix.
3. Decode after a rank-local prefill against decode after SP: tokens and logprobs.
4. DFlash acceptance histogram against SP.
5. Scheduler consensus under random arrivals and aborts (`rank_consensus` on).
6. SWA occupancy with 4 prompts in flight.
7. Memory peak.

**Speed:** only on the judge.
