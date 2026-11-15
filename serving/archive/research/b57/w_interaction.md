# Batch 57 job 3: snap-W1 with both flags (`--layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj`, 0.78)

Labels: V = read in source; E = estimate.

**W1 is a clean union (V):**
- the MoE forward (`_forward_experts`) and the SP expert path (`_sp_pass_lends` ... `_forward_sp_experts_gathered`)
  are identical to snap-V3's;
- the three lending files are identical to V3's;
- `_all_to_all_matmul_into` is identical to U1's.
- So the interaction is only what the two paths share: the TP communicator, the streams, the allocator, NVLink.

## One SP layer, in issue order (16K rows, eager)
| # | Step | Stream | Collective on the TP comm (`device_group`, one NCCL communicator) |
|---|---|---|---|
| 1 | qkv: `column_parallel_g_matmul` -> `_gather_matmul_into`: P sub-gathers (P = 4 at 16K), GEMM per arrived part | sub-gathers on the high-priority `_collective_stream` (it first waits for main); GEMMs on main, each after its part's arrival event | all-gather x P |
| 2 | attention | main | |
| 3 | o_proj: `sp_all_to_all_matmul` -> `_all_to_all_matmul_into`: `all_to_all_single` of the head outputs, one GEMM on the owner's rows with the full weight | **main** (no side stream) | all-to-all (point-to-point) |
| 4 | attention boundary (norm, residual) | main | |
| 5 | router + routing | MoE side stream (default priority), main waits for it | |
| 6 | early routes gather + route histogram (`_sp_pass_lends`: ≥ 5,120 rows, not capturing) | main | all-gather (1 MiB) |
| 7 | pre-expert projection, pre-expert norm | main | |
| 8 | expert-input gather (`sp_gather_shards`, shard order) | main | all-gather (128 MiB) |
| 9 | `read_counts` (host sync on the readback stream), `plan_loans` on the host | readback | |
| 10 | `_pull`: two copies from the donors' IPC-mapped tables after `released`; scale copies | pull stream; scales on main | |
| 11 | mask, own expert call, wait `arrived`, pack, `index_select`, borrowed call, `index_add_`; `released` recorded | main | |
| 12 | expert reduce-scatter (`sp_reduce_scatter_shards`) | main | reduce-scatter (128 MiB) |
| 13 | post-expert projection, FFN boundary | main | |

**Ordering is safe (V):**
- The group's collectives are issued in the same host order on every rank:
  - step 1's sub-gathers, then 3, 6, 8, 12;
  - then step 1 of the next layer.
- No two are ever in flight together on different streams.
  - Main waits for every part's arrival event in step 1 before step 2, so the side stream is idle when step 3 starts.
  - Step 1 of the next layer begins with `side.wait_stream(main)`, behind step 12.
- **The replicated o_proj removes the one place where the side stream needed a join:**
  - Without the flag, `_matmul_reduce_scatter_into` ends with `main.wait_stream(side)`, whose comment reads "keeps the
    group's collectives in one order".
  - With the flag, the o_proj exchange runs on main.
- **Nothing in V3's lending or early gather relies on that join or on the reduce-scatter.**
  - grep finds no `_collective_stream`, o_proj or reduce-scatter reference in the lending files.
  - The early gather only orders itself after the router join (`main.wait_stream(side)` of the MoE side stream).
- **The pull, readback and MoE side streams carry no NCCL work.**
- **Graph-captured passes** (≤ 2,048 rows): the all-to-all is an `eager_on_graph` break as in U, and lending never runs
  (`_sp_pass_lends` needs ≥ 5,120 rows and no capture).

**One judge-only contention, not an ordering hazard (E):**
- On a borrower, step 10's peer pulls (2 x 28 MB over NVLink by the copy engine) start while step 8's 128 MiB gather
  may still be running. Both use the rank's NVLink ingress.
- The gather is a collective and ends with its slowest rank. So in the worst case it is slower by about the pull's
  share: up to about 0.1 ms per lending layer.
- This is already true of V3 alone.
- **One-line fix:** make the pull wait for the gather (`scratch.pull.wait_stream(torch.cuda.current_stream())` in
  `_pull`, next to the `released` wait). The pull then overlaps the rank's own expert call, which is ≥ 1 ms at ≥ 6K rows
  and still finishes before the borrowed call.
- Rig: no effect (one GPU). Worth it only if a lending check shows TTFT first above the model.

## Allocator growth at 16K rows (E, from the code's tensor sizes; judge shapes, 8,192 hidden)
**The replicated o_proj replaces the pipelined reduce-scatter's partials** (up to 4 x 64 MiB = 256 MiB, kept until
the join). The all-to-all's transients are about 5 x 32 MiB = 160 MiB:
- `x` [16,384, 1,024], the rank's 16 heads x 64;
- the regrouped outgoing copy;
- incoming;
- the side-by-side features (`reshape` after a transpose copies);
- the output [2,048, 8,192].
- So the attention half's peak is about 100 MiB lower than U's own reduce-scatter path would be.

**Lending's transients sit in the MoE half,** after the attention half's tensors are freed:
- histogram, packed rows / ids / weights;
- `index_select` and borrowed outputs, ≤ about 60 MB each.
- V3 measured +502 MiB of allocator growth at 16K, against +540 without lending and +978 for S2.

**The two peaks do not overlap.** W's growth is about max(V3's MoE peak, the smaller attention peak): about +450-500
MiB, no more than V3's.

**Static memory** is U's: the full o_proj weights +8.3 GB at load, set off by mem-fraction 0.78, plus the same 0.86 GB
lending scratch as S2 / U. Expected `over_stock_gb` ≈ U's, minus about 0.4 GB.

## Predicted 32-user number for W at 0.78 against U (E)
**Lending v2 against v1, from the H100 bench:**
- slowest-rank expert time x0.796 against x0.828 at 16K rows: -3.9% of the expert stage, about -0.16 ms of a ~9.0 ms U
  layer, i.e. -1.8% per first-wave chunk;
- and the 5,120 floor puts the later-turn SP batches (6.1-6.6K rows, about 40 at 32 users) under lending at x0.80:
  about -11% per such batch (57% expert share x 20%).
- The early gather removes about 0.1 ms of host bubble per lending layer at 6-8K.

**Against U's 32-user budget** (first wave about 81 s, later SP about 15 s, decode about 30 s; Batch 55's model), at
the usual 40-60% transfer of local measurements to the judge:
- first wave -0.6..-0.9 s;
- later-turn batches -0.6..-1.0 s;
- bubble -0.2 s.

**W = U x (1.008..1.018), central about +1.2%.**
- If U lands in its predicted 30,700-32,200: **W 31,000-32,800 tok/s/GPU**.
- TTFT first about 0.5-1 s below U's; TTFT later about 0.05-0.1 s below.
- Memory as U (-0.4 GB); startup as U + V3's load work (about the same as S2 + U's).
- Batch 55's model gave W vs U +0.4% with only the floor modelled. The bench's better v2 factor adds the rest.
- **Below U - 1%** = the v2 plan's extra loans cost more on the judge than the bench says (two pulls per borrower, a
  donor serving four).
