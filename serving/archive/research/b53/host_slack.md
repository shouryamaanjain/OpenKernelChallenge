# Batch 53 job 2: host slack for lending, i.e. sending the routes gather and the count before the pre-expert projection

**Scope.** The reorder is already built in wt-g = snap-V1 (`srt/models/muse_spark.py` 1030-1035, 1126-1152,
1175-1239). This note answers the questions against that code and proposes three refinements.

Labels: V = verified by reading or by a CPU run here; E = estimate (judge H200, TP8, unless noted).

## 1. What the router takes, and the orders today (V)

**Router input.**
- The router reads the FFN input `ffn_input`: the bf16 `[shard rows, 8192]` output of the fused attention boundary
  (post-attention norm, residual gate, pre-feedforward norm).
- At prefill sizes on SM90 it runs as `gate.forward_split2`: two bf16 GEMMs against the hi / lo halves of the fp32
  weight, accumulated in fp32. The decoder layer then asks the boundary for no fp32 copy (line ~1340).
- Below `ROUTER_GEMM_MAX_TOKENS` it uses `router_input` (fp32) via `F.linear` or the CuTe GEMV.
- **It never reads the pre-expert projection or the pre-expert norm, so the reorder is legal.**

**SP eager path, S2 order (snap-S2 1000-1210):**
1. side stream: router + routing op, in parallel with the main stream: `pre_expert_proj` (`bf16_gemm_dispatch`, 8192 -> 4096, on the shard);
2. join;
3. `_forward_sp_experts`:
   - `pre_expert_norm`;
   - routes all-gather;
   - `count_routes`;
   - expert-input all-gather;
   - `read_counts`;
   - `plan_loans`;
   - `run_experts`;
   - expert reduce-scatter.

**V1 order (wt-g / snap-V1):** when `sp_active and self.sp_lends_experts`:
1. side: router + routing;
2. **main waits for side** (1034);
3. routes all-gather + `count_routes` (`_gather_sp_routes`, 1175);
4. `pre_expert_proj`;
5. join (a no-op now);
6. `pre_expert_norm`;
7. expert-input all-gather;
8. `read_counts`, then plan, then run, then reduce-scatter.

**Decode / verify (graph-captured, not SP).**
- side: router (GEMV / F.linear) + routing with packed ids.
- main, in parallel: `pre_expert_proj` via `gemm_ag` (TP-split GEMM + all-gather), with `prepare_early` (≤ 128
  rows, non-Marlin) or `normed_early` (Marlin) before the join.
- Then the join and the experts (fused finalize + all-reduce where possible).
- **V1 does not touch this path:** its gate is `sp_active`.

## 2. A hidden host sync that both orders carry: `torch.bincount` on CUDA (V)

**The sync.**
- `count_routes` uses `torch.bincount(topk_ids.reshape(-1), minlength=E)`.
- In the container's torch (2.14.1, git 5c48869), `_bincount_cuda_template` does
  `at::aminmax(self)`, then `*self_min.cpu()...` (validation) and `self_max.item()` (`nbins`). Source fetched at that
  exact commit.
- **So `count_routes` blocks the host twice until the main stream has drained up to the count.**

**Its effect in S2.** The host waits for GEMM + norm + routes gather before it can issue the expert-input gather. The
GPU idles for the two readback round trips.

**Its effect in V1.**
- The host waits for router + routes gather before it can even issue the projection, and the GPU idles meanwhile.
- After that the GEMM, norm and gather are issued. `read_counts` then returns quickly and the plan overlaps them.
- So V1 still gets its slack, but it pays the bubble.

**Fix (sync-free, exact, the same on every rank).** Integer atomics are order-independent:

```python
def count_routes(topk_ids, num_experts):
    flat = topk_ids.reshape(-1).to(torch.int64)
    counts = torch.zeros(num_experts, dtype=torch.int64, device=topk_ids.device)
    counts.scatter_add_(0, flat, torch.ones_like(flat))
    return PendingCounts(counts=counts, ready=torch.cuda.current_stream().record_event())
```

**Cost.**
- About 4 small launches, about 10 us of GPU, no host sync.
- Alternatively, a 256-bin shared-memory histogram in `expert_lending.cuh`: 1 launch.
- Saves 2 readback round trips per lending layer: about 20-40 us of GPU idle (E), i.e. 1.2-2.4 ms per lending pass
  (60 layers).

**Unit check (rig GPU).**
- Equal to `torch.bincount` on random ids (0..255, empty experts, 1 row, 20,000 rows).
- `torch.cuda.set_sync_debug_mode("error")` around the call must not raise.

**Optional extension, also sync-free: exact taken counts.**
- Count `(expert, row % 8)` into 2,048 bins.
- The host then knows each loan's taken routes exactly, so `num_slots` can be exact.
- On recorded routing **18-20% of today's slots are padding** (`dup_rows.log`). They all `index_add_` zeros into row
  0, an atomic hot spot.

## 3. GPU time in flight after the host's sync (E; judge H200, TP8)

**Inputs.**
- Shard rows 2,048 / 1,024 / 768 at 16K / 8K / 6K.
- Projection GEMM (`M x 8192 x 4096`) about 0.21 / 0.11 / 0.10 ms. 256 / 128 / 96 output tiles of 128x256, so 8K and
  6K take one wave.
- Pre-expert norm about 0.01 ms.
- Expert-input gather 0.35 / 0.17 / 0.13 ms (given).
- Host work after the sync, v2: plan 88 us per layer on the recorded stream (`tests/lending_plan_check.py` on wt-g,
  V, CPU), plus pull, mask, count / pack and launches. In total **about 0.27-0.30 ms**.

| rows | S2 order: in flight after sync | V1 order: in flight after sync | S2 bubble (host 0.27-0.30) | V1 bubble |
|---|---|---|---|---|
| 16,384 | gather 0.35 ms | GEMM + norm + gather ≈ 0.57 ms | 0 | 0 |
| 8,192 | 0.17 ms | ≈ 0.29 ms | 0.10-0.13 ms | ≈ 0-0.01 ms |
| 6,144 | 0.13 ms | ≈ 0.24 ms | 0.14-0.17 ms | ≈ 0.03-0.06 ms |

**What V1 costs: the router no longer overlaps the projection.**
- Before, split2 ran on the side stream beside the projection. Now the main stream waits for it.
- Split2 at these sizes is two N = 256, K = 8192 GEMMs: 16-32 output tiles, so latency-bound, about 20-40 us each
  unless cuBLAS splits K. With the routing op that is **about 40-80 us per lending layer, at every size (E)**.
  - Measure it: `research/b53/router_order_bench.py` prints router alone, projection alone, overlapped (S2) and
    serialized (V1) for M = 768 / 1,024 / 2,048 / 4,096 (rig H100, 1 min).

**Net per lending layer (E).**
- 8K: +0.02..+0.09 ms.
- 6K: +0.06..+0.13 ms.
- **16K: -0.04..-0.08 ms**, i.e. about -2.4..-4.8 ms per 16K chunk, because S2's gather already hid the host work
  there.
- The 6K-8K passes are the later-turn batches and the tails, so V1 is a gain there and a small loss on the first-turn
  16K chunks.

## 4. Proposed refinements to the V1 change (sketch; lines are wt-g `muse_spark.py`)

**(a) Gate the early gather on passes that lend.**
- The current gate (1031) is `sp_active and self.sp_lends_experts`. It applies to every SP pass when the flag is on,
  including prefill graphs (≤ 2,048 rows) and the 4,096-5,119-row eager passes that do not lend.
- Those passes pay the router serialization for nothing.
- Use the pass size the routes gather will have (SP input rows are the padded shard):

```python
rows = hidden_states.shape[0] * self.tp_size          # = topk_ids.shape[0] after the gather
early = (sp_active and self.sp_lends_experts
         and _SP_LENDING_MIN_TOKENS <= rows < _SP_EARLY_ROUTES_MAX_TOKENS   # (b)
         and not torch.cuda.is_current_stream_capturing())
if early:
    main_stream.wait_stream(side_stream)
    sp_routes = self._gather_sp_routes(topk_scores, topk_ids)
```

**(b) `_SP_EARLY_ROUTES_MAX_TOKENS`.**
- 12,288 if the bench confirms the router costs ≥ 40 us; drop the bound if it shows < 15 us.
- At 16K the S2 order already hides about 0.3 ms of host work behind the 0.35 ms gather.

**(c) Make `count_routes` sync-free (section 2).**
- Then in both orders the host issues everything up to the expert-input gather without blocking.
- `read_counts` becomes the only sync. It waits only for the count, a few us after the routes gather.

**Not recommended: keeping the router on the side stream and issuing the routes gather there.**
- The gather kernel becomes ready only after the router finishes. By then the projection GEMM holds the SMs (a
  persistent / full-smem GEMM does not yield), so the sync would land after the GEMM and the gain would be gone.
- It also puts a TP collective on a non-main stream inside the MoE.

## 5. Hazards checked (V by reading)

**Correct today:**
- **NCCL order.**
  - The routes gather runs on the main stream after the join.
  - The o_proj reduce-scatter's collective stream was joined into main before the MoE (`main.wait_stream(side)` at
    the end of `_matmul_reduce_scatter_into`).
  - The experts capturer's `sp_exit_gather`, if enabled, is issued after the routes gather on every rank.
  - So the group's collectives keep one order and never overlap.
- **Lifetimes.**
  - The side-stream tensors (`topk_scores`, `topk_ids`, `router_logits`) are recorded on main (1072-1080).
  - The gathered routes and the counts are allocated on main.
  - `read_counts` copies on the readback stream after the `ready` event and blocks, so the counts cannot be freed
    under the copy.
- **Graph capture (current gate, flag on).**
  - The routes gather is an `eager_on_graph` break.
  - The segment ends after a proper join (1034), so `capture_end` has no unjoined stream.
  - In the next segment, the second join (1071) waits on a side stream that is not capturing. The breakable graph's
    `wait_stream` hook skips that wait (`_hooked_wait_stream`: `if not _is_stream_capturing(other): return`), so
    capture does not fail.
  - The segments split at a different point than with the flag off; the math is the same.
  - With refinement (a), captured forwards are unchanged.
- **Decode reorder** (router-first side stream, `prepare_early`, `normed_early`, `gemm_ag`): untouched (`sp_active`
  false).
- **Numerics:** same kernels on the same inputs. V1 with and without the early gather should be bit-identical
  except for lending v2's `index_add_` duplicates (job 3, item 6): about 2-3% of the taken routes sit on rows that
  appear twice. So expect a few 1-ulp rows, not 0.00e+00, in a same-tree A/B with lending on.

**Watch:**
- **megamoe + lend flags together** would issue a routes gather that the megamoe path never uses. It is issued on
  every rank consistently, so it is harmless. The lending validation already demands the Marlin runner.

**To measure on the rig (no judge run needed).**
- `router_order_bench.py`: the V1 cost per layer.
- The `count_routes` unit check above.
- A same-tree pair of V1 with lending on (forced), early gather on vs off (one shim edit of line 1031). It should
  be identical except the duplicate-row ulps.
