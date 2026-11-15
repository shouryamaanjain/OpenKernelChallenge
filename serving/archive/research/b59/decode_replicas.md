# Batch 59 job 3: decode expert replicas, a first look (go / no-go input)

**Labels:**
- M = measured (by the coordinator, or by this batch's CPU runs);
- V = read in source (a helper read wt-j's decode path; I re-checked the key points);
- S = from the judge's logs via earlier batches;
- E = estimated;
- I = inferred.

**Verdict:**
- **2 slots: conditional GO.** Only with the assign step folded into the expert kernel's prologue (≤ 2 us), and after a
  32-user KV check on the rig. Expected +1.6..+2.1% at 1 user, +1.1..+1.6% at 4, +0.2..+0.6% at 16 / 32 (E).
- **4 slots: NO-GO on today's memory.** 6.8 GB per rank takes the KV pool below the 32-user working set.

## (i) How decode reaches the expert kernel, and where an assign step fits (V)

**The judge's (Hopper) path, per MoE layer, inside the verify graph:**

**Side stream:**
1. **Router GEMM.** It runs redundantly on every rank, on a replicated fp32 weight [256, 8192].
   - M ≤ 8: `F.linear` in fp32, i.e. cuBLAS TF32. The CuTe GEMV is SM100-only.
   - M > 8: `forward_split2` (two bf16 GEMMs with fp32 output, plus an add).
2. **Routing kernel** (`routing.cuh:103-273`). One warp per token and one token per CTA (grid = M).
   - Each lane holds 8 experts; 8 rounds of warp max plus a ballot pick the winners.
   - Ties go to the lowest global id.
   - It writes `topk_ids` (physical) and `topk_weights`, plus `packed_topk_ids`. **The SM90 path drops
     `packed_topk_ids`** (`fp4_moe.py:732-739`).

**Main stream, at the same time:**
- `pre_expert_proj` as `gemm_ag`: each rank computes its slice, then a multicast all-gather;
- `pre_expert_norm`.

**After the join:**
1. **The expert kernel** (rows8 below 9 tokens, rows32 up to 32, full up to 1,024). One persistent launch; the
   finalize / combine is fused.
2. **Custom AR v2** on [M, 4096]:
   - 1shot_push at M = 8;
   - 2shot_pull at 32;
   - 2shot_pull multicast at 128 / 256.
3. `post_expert_proj` as `gemm_local`.
4. `all_gather_norm_residual`.

**`ar_workspace` (the fused finalize + all-reduce) exists only on Blackwell** (`muse_spark.py:1452`). On H100 / H200 it
is None, so it plays no part here.

**Where the assign step can sit, best first:**
- **(a) Inside the expert kernel's prologue.**
  - Every CTA already loads all M × 8 ids (`nvfp4_experts.cuh:1850-1856`, `:1937-1953`) and counts local experts
    after a `__syncthreads` (`:1964-1971`).
  - Global ids become local slots in one place: `S.eid = id - local_start` (`:1933`, `:1950`). The rows8 early-TMA
    mask (`:1891-1895`) is the other.
  - A deterministic decision there, made identically in every CTA of every rank, needs no extra launch and no
    extra sync. The combine follows `S.eid` (`:1650`), so a hosted expert's routes join this rank's partial sum
    automatically.
  - At M ≤ 8, warp 0 holds all 64 ids, so ballots can decide. The steps:
    1. make 8 per-rank touched masks of 32 bits;
    2. walk the 2-4 × 8 replicated experts in a fixed order;
    3. apply the min-max rule.
  - That is about 1-2 us (E), and it sits in front of the first weight TMA. At 1 user, each 1 us costs about 0.55%
    of the step.
- **(b) A "last CTA" epilogue in the routing kernel, on the side stream.** It needs a threadfence and an atomic counter
  that resets itself (safe in a graph), and it re-reads M × 8 ids from L2.
  - It is free only if the side branch (router + routing) finishes before the main branch (`gemm_ag` + all-gather +
    norm). That is inferred, not measured: needs an nsys trace.
  - The effective ids could go into the unused `packed_topk_ids` buffer.
- **(c) A separate 1-CTA kernel on the side stream.** Same condition, one more launch.

**Recommendation:** (a) for M ≤ 32, if it fits in ≤ 2 us; (b) if a trace shows side-stream slack.

**What rows8 / rows32 / full need for a per-slot weight / scale override (V):**
- **rows8 / rows32 (A path only).** A unit is a flat `cp.async.bulk` of 36 KB at `p.w1/w2 + (e·NMT + mt)·ASTG`. The
  sites:
  - `:750`, `:776` (`:774` MPASS): the producer;
  - `:455`: `build_order`'s early unit;
  - `:1804`, `:1818`: `warp0_schedule`;
  - `:1906-1918`, `:2002-2003`: the rows8 kernel-start loads, where e comes from the local mask.
  - **Change:** a per-slot base pointer (smem alias table) at these sites.
- **full (W path).** `tma_load3_ef(tm, 0, st, e·NMT + mt)` at `:782-783`, with four `__grid_constant__` tensor maps
  over the 32-expert bank, frozen at graph capture.
  - **Simplest option:** allocate the bank as [32 + R, ...], with the replica slots inside the same tensor. The
    existing maps then cover them, and an alias only changes the row coordinate to (32 + r)·NMT + mt.
  - This needs the host's exact shape check (`launch.cuh:39-41`) relaxed and the map dims raised to 32 + R.
- **Scales.** `gs1` / `gs2` are copied into shared memory at kernel start (`:1979-1982`) and read by e at
  `:1154 / 1164 / 1187 / 1214`. Copy the replica's two scales into the aliased slot's entries. Block scales travel
  inside the 1152 B granules, so the replica table must be packed identically (lending's scratch already is).
- **Bookkeeping stays at 32 slots, so a hosted expert has to borrow an idle local slot index.** Hard limits:
  - one expert per lane in `build_order`, key `(n<<5)|(31-lane)`;
  - `build_pairs7`, `cta_range`, the helper;
  - ctrl counter set 0 exactly full (`C_CNT1` = 64, `C_CNT2` = 96, `CSET` = 128);
  - uint8 `eid` / `prevr`, with NEXP as the sentinel and +64 as the W flag.
  - **Consequence:** at most (32 - touched local experts) hosted experts per step. At 32 requests even the busiest rank
    touches about 24 of its 32 experts (mean 20), so 8 or more idle slots remain: enough for 2-4 hosted experts.

## (ii) Can the ranks' decisions differ? (V / I)

**`topk_ids` are identical on all ranks, as far as the source shows:**
- **Router input.** The all-reduces broadcast identical bits:
  - 1shot_push reduces in source-rank order with fp32 accumulation on every rank (`custom_all_reduce.cuh:179-201`);
  - 2shot variants reduce each chunk once, at its owner, then broadcast ("every rank holds identical bits", `:292`).
  - The boundary norm runs redundantly.
- **Router GEMM.** cuBLAS with the same shape, GPU type and settings on every rank, and no atomics mode. Identical
  under cuBLAS's reproducibility guarantee (I, not proven).
- **Routing.** No atomics, a fixed order, ties to the lowest id.
- **Mapping table.** `local_expert_mapping` is the same global table on every rank.
- **The first rank-dependent operation** is `id - local_start` inside the expert kernel.

**What could still make them differ:**
1. **cuBLAS heuristics or workspace differing per rank.** For example, a different stream or workspace size makes
   cuBLAS pick another algorithm. Unlikely with identical captures, but **it is the one unproven link**.
2. **The replica table itself.** Hosts and slots per layer must be identical on all ranks: built from the same
   popularity data and with the same tie-breaks, and refreshed at the same step.
3. **CUDA-graph padding rows.** `num_valid_tokens` is never set, so padded rows carry real ids, the same on every rank.
   That is consistent, but padding rows then influence the assignment (harmless; mask them if M is known in-graph).

**A cheap guard:** a debug mode that all-gathers a 32-bit hash of each rank's assignment per layer and asserts that the
hashes are equal.

**Numerics:** moving an expert's routes to another rank changes which partial sum they join. The result stays
identical across ranks, but not bit-identical to the unreplicated run. This is the same class as lending, and it now
depends on the batch, i.e. on the other requests' routes.

## (iii) Gain per load, net of the assign step; memory

**Busiest-rank expert count per layer and verify step (M).**
- `rig/analysis/decode_replica_sources.py`, rerun here for 2 and 4 slots (`replica_slots{2,4}.log`).
- Replica sets are taken from ONE other conversation's first 16,384 prompt tokens.
- 25 other conversations' prompts do as well as the same conversation (5.63 vs 5.52 oracle at 1 request, 4 slots).
  So a static set chosen at startup from workload-like calibration prompts may do, with no refresh. General text does
  not (6.93).

| Requests | None | 2 slots | 4 slots | Ideal |
|---|---|---|---|---|
| 1 | 7.36 | 6.34 (-1.02) | 5.78 (-1.58) | 4.94 |
| 4 | 14.22 | 12.86 (-1.36) | 11.82 (-2.40) | 10.94 |
| 16 | 21.18 | 19.94 (-1.24) | 18.65 (-2.53) | 17.84 |
| 32 | 23.99 | 22.81 (-1.18) | 21.59 (-2.40) | 20.84 |

**Inputs** (`decode_gain.py` / `.log`):
- H200 cost per distinct expert: 6.4-7.0 us (M);
- 60 MoE layers per step;
- verify step: 10.9 ms at 1 user (S); 26.5-30.6 ms at 32 users (S); 13.5-15.5 ms at 4 and 20-24 ms at 16 (E);
- decode share of GPU time: 62 / 42 / 21-24 / 18-21% (S).

**tok/s gain (E), by assign cost per layer:**

| Slots | Load | Assign 3-6 us (separate step) | Assign 1-2 us (in-kernel) |
|---|---|---|---|
| 2 | 1 user | +0.2..+1.4% | +1.6..+2.1% |
| 2 | 4 | +0.4..+1.2% | +1.1..+1.6% |
| 2 | 16 | +0.1..+0.4% | +0.3..+0.6% |
| 2 | 32 | +0.05..+0.25% | +0.2..+0.35% |
| 4 | 1 user | +1.4..+2.8% | +2.9..+3.6% |
| 4 | 4 | +1.6..+2.6% | +2.2..+3.0% |
| 4 | 16 | +0.5..+1.1% | +0.8..+1.2% |
| 4 | 32 | +0.3..+0.7% | +0.5..+0.8% |

**Break-even assign cost per layer:** 6.5 / 8.7 / 7.9 / 7.6 us at 2 slots; 10-16 us at 4 slots.

**Memory: 28.3 MB × 60 layers = 1.70 GB per slot per rank.** It comes out of the KV pool, since mem-fraction stays at
0.73. patch-U (run 724b81b5) has 19.68 GB = 3.60M tokens, i.e. 5.47 KB per token.

| Slots | Replicas | KV pool after | vs the 2.75M live working set at 32 users (Batch 56) |
|---|---|---|---|
| 1 | 1.70 GB | 3.29M tokens | 1.20× |
| 2 | 3.40 GB | 2.98M | 1.08× |
| 4 | 6.79 GB | 2.36M | **0.86×: live prefixes evicted at 32 users** |

**Interaction with X2 (job 2):** a route-row MAXM of 20,480 adds +0.63 GB of scratch. Together with 2 replica slots
that is 4.0 GB, leaving 2.86M tokens = 1.04× the working set. Tight: check both on the rig together.

## (iv) Three biggest risks, and prior art

**Risks:**
1. **KV memory at 32 users**, which carries the largest score weight.
   - 2 slots leave 8% over the live working set (4% with X2 at 20,480); 4 slots go under it.
   - Prefix evictions at 32 users cost re-prefill, i.e. 16K chunks at about 0.55 s each. A few per run wipe out
     +0.3%.
   - Rig check: a 32-user soak with 3.4 GB less KV, reading the cache hit rate (0.92 today) and the prefill row
     count.
2. **Latency on the critical path, and refreshes.**
   - The assign sits between the ids and the first weight TMA of every layer. At 1 user, 2 us × 60 layers is 1.1% of
     the step: about a third of the 2-slot gross saving (3.8%).
   - A refresh moves 3.4 GB per rank over NVLink (about 10-20 ms) and must stay outside graphs and outside latency-
     critical steps. A static calibration set avoids refreshes altogether.
3. **Correctness, in ways that fail silently.**
   - Ranks that disagree on one assignment compute a route twice or never: wrong logits, no crash. Hence the hash
     guard.
   - Aliasing into idle local slots touches the 32-slot invariants: counters, uint8 `eid` / `prevr`, the restore
     records and the W-path tensor-map coordinates. Each needs a test against the unreplicated kernel at equal
     inputs (bitwise per route, sums within rounding).

**Prior art (web, generic queries; V = read, R = recalled, not re-checked):**
- **METRO, arXiv 2512.09277 (Dec 2025): this exact idea (V).**
  - Its claim: in memory-bound decode a GPU's MoE time follows the number of ACTIVATED expert replicas, so routing
    should balance activated experts, not tokens.
  - Token-balancing EPLB with 1.5× replication raised activated experts by about 30% and decode latency by 14% on
    Qwen3-30B.
  - Its per-step greedy assigns each touched expert to the candidate GPU with the fewest activated experts. It runs
    as a 1-SM CUDA kernel captured in vLLM's decode graphs, costs up to 26 us per layer (A100, 1.5×), and all ranks
    see all tokens via an all-gather before top-k (as in our TP decode).
  - Reported: throughput up to +21% decode-heavy, +4.2% prefill-heavy; decode latency -1.9..-21.8% (simulated on
    B200, 1.125-1.5× replication).
  - It reuses EPLB placement and does not say how it keeps the parallel greedy identical across ranks.
- **TensorRT-LLM wide-EP load balancer (V, blog part 1).**
  - Slots per rank, with hot experts occupying several slots. An ExpertId->SlotId routing table is "updated
    periodically".
  - In-place weight updates keep CUDA graphs valid (GB200 C2C copies from host memory).
  - The blog does not say how a token picks among replicas.
- **SGLang EPLB in the tree (V).** Redundant experts with "static" (nearest replica per rank) or "dynamic" (per (token,
  slot), by row index when rank-invariant) dispatch: token balancing, not activated-expert balancing.
  - Muse refuses `--ep-num-redundant-experts` (`muse_spark.py:634-638`) and bypasses `select_experts`.
  - **Reusable:** the expert-distribution recorder (to choose replicas), and lending's IPC peer tables,
    `experts_w*_scale_all` and kernel-layout scratch (to pull replicas at a refresh). Lending itself is eager / SP
    only.
- **DeepSeek-V3 report (R):** redundant experts for prefill; a dynamic redundancy strategy for decoding was "under
  exploration".

**Sources:**
- [METRO: Balance Activated Experts, Not Tokens (arXiv 2512.09277)](https://arxiv.org/html/2512.09277v1)
- [TensorRT-LLM: Scaling Expert Parallelism, part 1](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog4_Scaling_Expert_Parallelism_in_TensorRT-LLM.html)
