# Batch 52 job 2: TensorRT-LLM ISER-MoE in detail, and what our lending does not do yet

**Source:** TensorRT-LLM tech blog 32, "ISER-MoE: In-Switch Expert Replication for Load-Balanced MoE Prefill" (Nov
11, 2026). Read from the local copy fetched in Batch 14:
`research/ext14/trtllm/blog32_ISER-MoE_In-Switch_Expert_Replication_for_Load-Balanced_MoE_Prefill.md`.
- The implementation is TRT-LLM PR #19646 (merged as a prototype), plus PR #21373 (two-rank groups).
- All numbers below are theirs: DeepSeek-V4-Pro, 384 experts, top-6, NVFP4, 37.16 MB per expert. **R** below means
  load imbalance ratio = busiest rank / mean.

## What is replicated, chosen how and when
**Per MoE layer and per forward pass,** from that pass's own routing ("per-layer dynamic EPLB"):
- **Planned on the GPU, with no host step** (HALO-Q): ranks exchange their E route counts through a symmetric
  NVLink buffer, and all run the same deterministic planner.
- It costs 19.6-29.2 us.

**Capacity:**
- S helper slots per rank (3-4 evaluated; `num_slots = E + P x S`).
- Each owner exports at most S experts, among its min(S, H) heaviest.
- Each rank receives at most S replicas.
- **One expert can be replicated to a group of ranks at once:** aligned groups of P, P/2, P/4 or 2 consecutive ranks.

**Rule:**
- The target is the "water level" T = ceil(mean load).
- Repeat: take the busiest rank above T that can still export, and its heaviest home expert not yet exported.
- Send it to the finest aligned group that can absorb the whole expert at T, and whose members all have a free
  helper slot.
- Move up to the owner's excess over T of that expert's routes, coldest member first.
- Then **quota repair:** pairs of ranks trade quota on experts both host, to cut cross traffic (a locality concern:
  their dispatch is all-to-all).
- Then the routes are rewritten local-first.

**Storage:**
- Helper slots live after the home experts, in peer-accessible fabric memory.
- Default mode `per_layer_resident`: every MoE layer keeps its own helper slots, about 6.4 GiB per GPU at S = 3. A
  broadcast is **skipped when every member already holds the expert** in that slot, i.e. a cache across passes.
- `shared_banks` alternates two banks for all layers (about 297 MB) and copies every time.

## How the copies move
- **SM-issued TMA multicast, not the copy engine.** A fused kernel (HALO-Q, then the copy) runs on `auxiliary_sms`
  SMs (default 4, one CTA each) on the highest-priority stream.
  - Warps stage 8-KiB slices in shared memory and `multimem.cp.async.bulk` them to an NVLink-switch multicast
    address, so each byte leaves the owner once.
  - **SAMI:** the group members pull slices from the owner and multicast them, spreading the injection over all
    members' ports.
- **Overlap:**
  - The copy runs beside the shared expert. DeepSeek-V4 has one; **Muse has none**.
  - MegaMoE (persistent) waits only for the plan. It processes home tiles first; helper tiles wait at a device-side
    READY gate (a multicast counter per invocation) until every rank's copy has landed.
  - MegaMoE starts only after the auxiliary SMs hold their CTAs, so the persistent kernel runs on the remaining SMs.
- **Copy cost:** the replication kernel alone takes 128.7-340.6 us. SAMI copied 4 experts in 310-330 us beside a
  256-936 us shared expert, lengthening the span by 2.0 / 0.6 / 0.3% at 8K / 16K / 32K tokens per rank.
  - Owner-direct multicast: 0.98-1.20 ms and +36.3 / 14.7 / 2.9%.
  - With 8 SMs and none set aside, the copy slowed the shared expert by 49%.
  - **SM contention is the known failure mode.**
- **Point-to-point vs multicast:** a greedy point-to-point planner balances slightly better (R 1.001-1.009 against
  1.006-1.020). But its busiest owner sends 7 / 9 / 10 experts per invocation at EP8 / 16 / 24 (p99): 289-413 us at
  line rate.
  - The **owner fan-out hot spot** is their main argument for multicast.
  - Against tuned NCCL broadcast (2.31.2, LL128 + graphs), SAMI is 1.07-1.34x faster for one expert at 8-16 GPUs.

## How routes are split, and "bitwise identical"
- Placement fixes each replicated expert's **quota of routes** per host. The route rewrite assigns individual
  routes (local first). That is a count-based split, not a row-index rule like ours.
- **Bitwise identity holds because of their dataflow.** Replicas are byte copies; tokens keep their routing
  weights. In expert-parallel MoE every token's expert outputs are combined on the token's source rank, per
  (token, expert), in a fixed order, so where a pair is computed does not change the sum.
  - They report OFF / ON MegaMoE outputs matching bitwise.
  - This is attention-DP + pure EP, with no MoE tensor parallelism.
- **Our SP-gathered design reduce-scatters per-rank partial sums.** A lent route changes which rank's partial carries
  it, so the summation grouping changes: not bitwise. That is the known, accepted difference; the rig shows
  ≤ 4.4e-3 on lent rows.
  - Bitwise identity would need per-route (or per-(token, expert)) outputs combined in a fixed order: a per-route
    combine, which our reduce-scatter path does not have.

## Every number they give
| Quantity | Value |
|---|---|
| R per pass, mixed trace, 8,192 tokens/rank | 1.20 / 1.44 / 1.84 / 2.24 at EP4 / 8 / 16 / 24 (whole-trace EP8: 1.41) |
| Top-4 of 384 experts' share | 13.0-13.6% of a layer's assignments |
| HALO-Q replay, S = 4 | R -> 1.002 / 1.006 / 1.010 / 1.020 (98.4-99.0% of the excess removed); S = 3: 94.9-95.9% removed |
| Static EPLB from history, same 4 slots | R 1.06-1.07 at EP8 (an estimated 85-88% of the kernel gain) |
| Owner excluded from the group | 53% (EP8), 76% (EP16-24) of broadcasts |
| MegaMoE time model (GB200, EP8, 8K tokens/rank) | 513 + 1,051 x R us per layer |
| Kernel with replicas (copy excluded) | 1,999 -> 1,624 us (x1.23), 2.1% above balanced. Power-law routing: -17..-34%, within 0.3-3.5% of balanced. Balanced routing: -0.7..+0.4% |
| With planning, copy and READY included (skewed cells) | -15.6..-29.2%; balanced cells +0.2..+1.5% |
| E2E prefill-only (GSM8K, DEP8) | +6.9% on GB200 (2,285 -> 2,444 req/s, 99.2% of forced balance); +12.6% on Rubin (99.3%) |
| Disaggregated agentic traces, GB300 NVL72, S = 3 | P90 latency -3.1..-4.3%, output tok/s/GPU +1.4..+1.9% |
| Helper memory | about 6.4 GiB per GPU (per-layer resident, S = 3); about 297 MB (shared banks) |

## What our lending does not do yet
| # | ISER-MoE | Our lending (S2) | Worth adopting? |
|---|---|---|---|
| 1 | Planning on the GPU, no host sync (count exchange plus a deterministic GPU planner, about 25 us) | host readback of counts + Python plan: 0.11 ms + 0.16 ms of exposed issue time per layer | **Yes: the largest structural difference.** A CUDA plan kernel and device-side split tables would remove the per-layer host sync (about 0.15-0.25 ms per lending layer, E) and make lower floors pay. Medium-high work |
| 2 | S = 3-4 helper slots per rank; up to S exports per owner | 1 hosted, 2 lent per donor | **Yes:** job 1 says the per-donor limit binds first |
| 3 | One expert replicated to several ranks (groups) | one borrower per lent expert | partly. Splitting one very hot expert over 2-3 borrowers. Our split is in eighths, so a 3-way split needs a per-(expert, borrower) row range |
| 4 | Water-level target with an "excess over the mean" quota | gap-halving best fit per donor-borrower pair | the same idea; our greedy is within about 1% of a beam search (job 1) |
| 5 | Helper tiles wait at a device READY gate; home tiles start at once | the borrowed call is a second call after the main call | single-call aliasing (Batch 47) is our analogue; a per-slot ready flag in the kernel would match it |
| 6 | Per-layer resident helper slots; skip the copy if already present | scratch reused; every loan copies | low value: same-borrower repeats are only 16% (Batch 45), and the copy is hidden |
| 7 | Copies on 4 reserved SMs (TMA multicast), beside the shared expert | copy-engine pull beside the main call (no SMs; no shared expert in Muse) | ours fits Muse better; keep the copy engine |
| 8 | Bitwise identical (per-pair combine) | rounding differs (per-rank partials) | not reachable without a per-route combine |
