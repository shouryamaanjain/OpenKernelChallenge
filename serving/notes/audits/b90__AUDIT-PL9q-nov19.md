# Audit: PL9q1 (A) and PL9q3 (B) with the Nov 19 flags (three staggered parts, decode replica rows, 0.744)

I did a static, CPU-only read. I used no GPU, started no servers and ran no `okc`. My only runtime check was a CPU
timing of the pure-numpy `plan_replicas`, run inline with nothing written. Paths are relative to
`snap-PL9q1/python/sglang/` unless they say otherwise.

**Patches**
- A = `patch-PL9q1.diff`, sha256 `f870a768954557d5…`, 398,920 B.
- B = `patch-PL9q3.diff`, sha256 `ccae672dfd85010a…`, 399,250 B.

**Base:** `sglang` HEAD is 297e54fd. Its working tree carries an uncommitted edit to `muse_spark_fp4_moe.py`, so I
compared against `git show HEAD:` and checked that each patch applies with `git apply --cached --check` on a temporary
index built from HEAD. Both apply cleanly.

**Flags audited:**
- `swa-full-tokens-ratio=0.15`, `no enable-hierarchical-cache`, `enable-layernorm-sp`;
- `cuda-graph-max-bs-prefill=2048`, `mem-fraction-static=0.744`, `min-free-slots-delay=12`;
- `layernorm-sp-lend-experts`, `layernorm-sp-pipeline-pull`, `layernorm-sp-pipeline-part-tokens=10928`;
- `layernorm-sp-expert-replicas=2`, `chunked-prefill-size=32768`, `max-prefill-tokens=32768`.

## Verdicts

| Candidate | Verdict | Condition |
|---|---|---|
| A, flags as above (3 parts, replicas = 2, 0.744) | **GO WITH RISKS** | Only if Nov 18's `over_stock_gb` is <= about -2.3 GB (see R1). |
| A, replicas = 1, `mem-fraction-static=0.732` | **GO WITH RISKS** | Needs Nov 18 <= about -0.7 GB. |
| A, no replicas, 3 parts, 0.72 | **GO WITH RISKS** | The lowest-risk variant: memory equals Nov 18's reading. |
| B, flags as above | **GO WITH RISKS** | Same memory as A. It adds halves: every SP pass is pipelined; judge-untested. |

I found **no BLOCKER**: no rule break, no deterministic hang and no deterministic crash in the paths these flags turn on.

---

## Findings, most severe first

### R1. RISK (memory rule): 0.744 adds about +3.3 GB to the peak against the Nov 18 configuration, and the margin is unvalidated

**Where:**
- `mem-fraction-static`, applied in the post-capture KV sizing (`srt/model_executor/model_runner_components/kv_pool_runtime.py:76`:
  headroom = `pre_model_load_memory x (1 - f)`).
- The bank: `srt/layers/muse_spark/muse_spark_nvfp4_moe.py:157-174`.
- The outboxes: `srt/models/muse_spark.py:2045-2060`.

**What goes where:**
- These are allocated at load, before KV sizing, so they shrink the KV pool and do not raise the peak:
  - the replica bank;
  - the 3-part outboxes;
  - the lending and expert-kernel scratch.
- What moves the peak is the fraction itself:
  - (0.744 - 0.72) x 137.3 GiB (judge log: "Load weight begin. avail mem=137.30 GB") = **+3.30 GiB**, about +3.3 in
    the judge's "1.4 GB per 0.01" units.
  - The bank plus the outbox delta (3.16 + 0.13 GiB) eats the same amount, so the KV pool stays where Nov 18 has it
    (about 3.0M tokens).

**Expected reading:** Nov 18's reading + 3.3 GB (± about 0.5 GB for three-part and fragmentation differences).
- With the inherited Nov 18 prediction of -4.3..-2.75 GB, Nov 19 lands at **-1.0..+0.55 GB**.
- `AUDIT-PL9q2-delta.md` D1 used an upper-bound model (bound fully used + U + overshoot + multimem buffer). It gives up
  to about +1.1 GB at 0.744.
- No judge run has yet exercised `bound_pass_memory`; Nov 18 is the first.

**Scenario:** Nov 18 reads -1.5 GB. Then Nov 19 at 0.744 reads about +1.8 to +2.3 GB, and the run is flagged.

**Cheapest test / fix:** decide the Nov 19 flags from Nov 18's whole-ladder reading. To keep at least 1 GB of margin:
- replicas = 2 at 0.744 needs Nov 18 <= -2.3 GB;
- replicas = 1 at 0.732 needs <= -0.7 GB;
- no replicas at 0.72 needs <= +1.0 GB.

**Coverage:** `AUDIT-PL9q2-delta.md` D1 (at 0.74), `AUDIT-PL9q1-fresh.md` R1, `AUDIT-PL9p.md` R1. No test covers it;
only a full judge ladder shows the peak.

### R2. RISK (correctness): replica moves on 8 real ranks never ran, and their blast radius is wider than stock's

**Where:**
- Kernel: `kernels/jit/csrc/muse_spark/nvfp4_experts.cuh:291-312` (`replica_moves`), `:1973-2051` (A-only builds,
  moves in warp 0), `:2099-2125` (the wide `full` build, moves after all ids).
- Fill: `srt/layers/muse_spark/muse_spark_expert_replicas.py:192-222`, called from `srt/models/muse_spark.py:1169-1174`.

**Checked by reading:**
- Every rank derives the same moves from the same ids and the same table:
  - `plan_replicas` is integer numpy with float64 sums of integers below 2^53;
  - its input is the all-gathered `topk_ids`.
- The owner masks the moved slot (`lent`) and the host aliases an idle slot. A free slot always exists, because a move
  requires `counts[host] + 1 < counts[owner] <= 32`.
- Every weight and scale access goes through `bank_row` / `alias_row` (`:548, :825-855, :1884-1900, :2017, :2133-2134,
  :2156`).
- The scales round-trip exactly (fp32 -> Python float -> fp32), and the rows are byte copies.
- Builds over 1,024 tokens (`route_rows`) have `REPLICAS = false`. So no SP pass, part or half moves anything.
- The borrowed call passes `no_replicas`.
- The byte-packed counts cannot carry or borrow across ranks.
- Moves are used by:
  - every decode / verify call: 8 / 32 / 128 / 256 tokens, i.e. the rows8, rows32 and full builds;
  - every prefill of 1,024 tokens or fewer.

**Scenario:**
- If any one token's top-8 differs between ranks, the routed-expert sets differ, then `counts` differ, and so do the
  moves of unrelated experts. Routes of other requests in the step are then computed twice or not at all.
- Stock EP without A2A also needs rank-identical routing, but there a mismatch only damages the mismatching token.
- Rank-identical activations hold today: all-reduce outputs are identical on every rank, and the pulled reduce-scatter
  computes each shard on one rank and all-gathers it. So this is a wider blast radius, not a new requirement.

**Coverage:**
- `rig/tests/experts_replica_check.py`: 8 simulated ranks in one process, the op with a table is bit-identical to hand
  moves on a plain bank, 96 steps.
- `replica_real_pair.sh`: e2e on 4 ranks.
- pl18-2 / pl32: two parts, fills 20, clean.
- pl35-1 / pl36-3: three 2,732-row parts with `RIG_LEND_MIN_TOKENS=1024`, so the fill does happen in three-part
  passes; clean, but outputs were not compared.
- `AUDIT-PL9q2-delta.md` §4.

**Not covered:**
- 8 real ranks.
- Real-weight decode at 16 / 32 users (the `full` build) with a table filled from a 74K prompt.
- An output comparison with replicas on vs off in a three-part run.

**Cheapest test:** rig `replica_real_pair.sh` with three parts (RIG_LEND_MIN_TOKENS as in pl42), plus one judge
check at 4 users. That check exercises the rows32 build and the fill in the first turn, and compares against stock.

### R3. RISK (hang becomes a crash; performance): three staggered parts have never run on the judge

**Where:** `srt/layers/layernorm_sp_pipeline.py`:
- `:46-50` (`_admitted = 1` when there are more than 2 parts);
- `:59-99` (`_next_running` / `keep_order` / `hand_over` / `_finish`);
- `:277-283` (300 s host spin, then `RuntimeError`).

**Checked by reading:**
- **Turn order.** The order is 0; then 0-1; then round robin over 0-1-2. Part j trails part j-1 by one exchange, so
  `keep_order` rarely loops.
- **KV order at layer L.** Every earlier part enqueues its layer-L KV write before the later part's layer-L attention:
  each part gets one turn, X1(L) to X2(L), before the later part resumes.
- **Failure path.** It unwinds all local threads. Peers then raise after 300 s (a crash, not a hang).
- **Rank agreement.** Exchange counts per part are rank-uniform. `_pulls` and `partial_out` decide by bytes, and lending
  plans and cuts derive from identical data.
- **Exchange sizes.**
  - The largest part is 15,023 rows (25,951-row pass). Its o_proj partial, 15,024 x 8,192 x 2 = 246,153,216 B, equals
    the capacity exactly. The check is `<=`, so it goes over the pull path.
  - The taps are at most 153.8 MB.
- **No mixed waits.** No NCCL or custom-AR GPU-side barrier runs inside a pipelined pass with these flags. Every GPU
  wait targets an event the peer's host has already recorded, so `trim_cache` / `.cpu()` syncs cannot deadlock.

**Scenario:**
- Host time per part-layer on 8 ranks: about 1.5x the hand-overs of two parts per pass, plus three `read_counts`
  syncs per layer. The pass becomes host-bound (performance).
- A > 300 s single-rank stall inside a pass: a crash.

**Coverage:**
- pl34-1 and pl36-1: three parts, bit-identical.
- pl35-3: soak, 4/4 clean, 12 trims.
- pl35-1 / pl36-3: judge shape, clean.
- `AUDIT-PL9q2-delta.md` §5, `AUDIT-PL9p.md` R3.

**Not covered:**
- 8 ranks.
- 10,928-row parts.
- A 15,023-row part at exactly the outbox capacity.
- Part 2's outboxes under real load.

### R4. RISK (B only): every SP pass of 4,096 rows or more becomes a pipelined pass of two halves

**Where:** `snap-PL9q3/.../srt/layers/layernorm_sp.py` `pipeline_cuts` / `pipeline_outboxes`.

**What changes:**
- Later-turn passes of 4K-15K rows at 4-16 users, and the 8,624-row tail of a 74K prompt, now run as halves.
  - They use the pull transport instead of NCCL.
  - Halves under 5,120 rows no longer lend.
  - Per-row transient memory rises from about 120 to about 197 KB/row for those passes, still under the same 7.0 GiB
    bound.
- `max(2, …)` closes the latent IndexError of q2 (`AUDIT-PL9q2-delta.md` D3).

**Coverage:**
- pl37-1: halves vs chunks, bit-identical.
- pl37-2: judge shape, clean.
- `AUDIT-PL9q2-delta.md` §3 and D5.

**Not covered:** the judge (8 ranks, host cost of halves), and B together with replicas = 2 (pl42 PL9q3 was not yet
run).

### R5. RISK (performance, carried from Nov 18): KV pool vs 32-user demand without the host tier

- About 3.0M tokens against about 2.75M demand, by design the same pool as Nov 18 (R1 arithmetic).
- An overflow means retract and recompute, not an error.
- pl38's "OOM 1" is a rig artifact: `torch.OutOfMemoryError` on the shared 4-rank card, "770 MiB free". It is not
  evidence of an overflow crash, but it is not evidence of a clean overflow either.

**Coverage:** `AUDIT-PL9p-no-host-tier.md`, `AUDIT-PL9q2-delta.md` D2.

### N1. NOTE (latent crash, unreachable with these flags): a pass of more parts than provisioned

**Where:** `layernorm_sp_pipeline.py:245-246, 270`; `layernorm_sp.py:291-297`.
- `_pulls` checks bytes, not the part index. If a pipelined pass ever has more than `parts` parts (here 3), part 3
  indexes `_outboxes[rank][3]`, raises IndexError on every rank and crashes the server.
- The scheduler caps a prefill batch at `chunked_prefill_size` = 32,768 rows
  (`srt/managers/schedule_policy.py:900-943`). Dynamic chunking and mixed chunk are off, so the most is 3 parts.
- **Fix:** also require `_pipeline.current_part() < len(_pull_transport._sent)` in `_pulls` / `partial_out`.

### N2. NOTE (TTFT, once per process): the replica fill runs on the host inside the first lending pass

**Where:** `muse_spark.py:1169-1174`.
- Per MoE layer: `source.cpu()` (a sync) plus `plan_replicas`. I timed the latter at 18-20 ms (R = 2, 8,192 rows,
  skewed synthetic routing; 34 ms at R = 4), so about 1.2 s over 60 layers, inside the 1-user rung's first turn.
- With three parts the source rows are part 0's rows 2,736-10,927, which reach further into the prompt's opening than
  with 16K parts. That affects table quality only.
- **Coverage:** `AUDIT-PL9q2-delta.md` D4.

### N3. NOTE (state kept between calls)

**Kept for the process lifetime, identical on every rank:**
- The replica table, its rows and `filled`, per layer.
- Lending's IPC peer views (`experts_w13_peers`) and `experts_w13_scale_all`.
- `PullTransport._sent` and the shared-memory `_recorded` counters (monotonic).
- `_unreleasable`.
- The expert-kernel `ctrl` generation parity.

**Reset after each pass:** `_pipeline` and `_sp_state` are restored by `run_pipelined`'s `finally`.

**Behaviour over time:**
- 2nd and 10,000th call: unchanged behaviour.
- `flush_cache`: no effect, since none of this lives in the KV cache.
- After a weight reload (`update_weights_*`), the replica rows and lending views would be stale and outputs wrong.
  That path is not used by the judge; a reviewer would ask for a refresh.
- After an exception, the process dies anyway.
- Later requests' rounding grouping depends on the first long prompt's routing, the same class as EPLB.

### N4. NOTE (lossless): the same classes as already audited

- Lending adds one bf16 rounding of a partial (`index_add_`).
- Replicas regroup the cross-rank sum; the moved route is rounded once, in the host's fp32 combine.
- The pulled reduce-scatter sums in rank order in fp32.
- The verify-attention kernel uses `ex2` / `rcp.approx`, as FA3 does.
- Column-sliced GEMMs (gemm_ag up to 512 / 64 rows on SM90, the DFlash split fc).
- Halves and parts behave like a smaller chunk size, reading every key from the FP8 cache.
- No downcast, no skipped route:
  - each route is computed exactly once (lending: the same (expert, split) rule for mask and pack, and
    `num_slots >= taken`);
  - padding slots add exact zeros;
  - the kernel uses integer atomics only, so it is deterministic.
- **Coverage:** `AUDIT-PL9p.md` R4 and PL5's judge correctness pass.

### N5. NOTE (special-casing): no load-level constant in code

Each constant, and what kind it is:

| Constant | Kind |
|---|---|
| `_SP_GATHERED_EXPERTS_MIN_TOKENS` 4096 | Threshold (flag-overridable), from the custom AR 16 MB cap |
| `_SP_LENDING_MIN_TOKENS` 5120 | Measured threshold |
| `_MIN_PART_TOKENS` 4096 | Threshold |
| `_MAX_PARTS` 8 | Capacity |
| `_PULL_MIN_RATE` 50e9 | Capability probe |
| `_PASS_BYTES_PER_ROW` 224 KiB | Capacity bound, measured 197 KB |
| `_PEER_TIMEOUT_S` 300 | Timeout |
| `_MIN_MOVED_ROUTES` 512, `_BORROWED_CALL_ROUTES` 512 | Measured |
| `_MAX_LOANS` 8, `MAX_LENT` 4 / `MAX_BORROWED` 2 | Capacity |
| `SOURCE_ROWS` 8192 | Heuristic ("a prompt's opening routes unlike decode"; workload-informed but generic) |
| `_TIE_SHARES` 840 | Exactness constant |
| `step_rows` | From the spec draft length |
| `MAX_REPLICA_TOKENS` 1024 | Kernel capacity |
| `_MAX_ROWS_PER_LAUNCH` 20480 | Capacity |
| Kernel variants at 8 / 32 / 1024 tokens | Build capacities. 8 and 32 coincide with 1 and 4 users x 8 draft tokens; defensible as batch buckets, but a reviewer may ask. |
| Verify-attention plan constants | Occupancy-driven |
| `_SM90_MAX_TOKENS` {4096: 512, 8192: 64} | Measured |

The flag value 10928 is ceil(32,768 / 3) aligned to 8, i.e. chunk-derived, and it is a flag, not code.

### N6. NOTE (unchanged since earlier runs)

- `CUDA_MODULE_LOADING=EAGER` is set by default under SP (`entrypoints/engine.py:1925`).
- The DFlash fc multimem buffer is 536,870,912 B, built lazily after KV sizing and outside torch's statistics
  (`models/dflash.py:793`). Its cost is already in every earlier judge reading.

### Patch rules

- Every file is under `python/sglang/`, none under `srt/model_loader/`, and every path is a `.py` or `.cuh` source.
- No renames, no binary changes; 12 new files with mode 100644.
- Longest added line: 120 characters.
- Sizes are under 400,000 B: A 398,920, B 399,250.
- Readable: nothing encoded. The bit packing in `_pack_matrix` is explicit and commented.
- Every flag is a field of this tree (`srt/arg_groups/fields/parallel.py`; the hook validates replicas 1-4 with
  lending, and part-tokens % tp).
  - `layernorm-sp-expert-replicas` and part-tokens 10928 have never been sent to the judge, but the rig parsed both
    (pl35/36/42 queues).
  - None is on the judge's fixed list.

---

## Memory table (per GPU, judge shapes, these flags)

| Buffer | Bytes | When | Effect on peak |
|---|---|---|---|
| Replica bank, 60 NVFP4 layers x R x 28,311,552 | R=2: 3,397,386,240; R=1: 1,698,693,120 | Load | 0. Static, shrinks KV, offset by `mem-fraction` +0.024 / +0.012 |
| Pull outboxes, 6 slots x 2 x 15,024 x 8,192 | 1,476,919,296 (two parts at 16384: 1,342,177,280) | Load | 0. Static, -0.13 GB of KV |
| Outbox probe at load (payload + 8 x received) | 2,215,378,944 | Load, freed | 0. Before KV sizing |
| Expert kernel scratch (inter + zbuf 671 MB, tiles 385 MB) | about 1,056,256,000 | Load | 0. Static (unchanged) |
| Lending scratch, 2 rows | 56,623,104 | Load | 0. Static |
| Verify-attention workspace | 4.6 MB | Load | 0 |
| Projection push capacity | 4 MiB | Load | 0 |
| Peer IPC mappings (outboxes, expert tables) | 0 local | Load | 0 |
| SP pass bound: 32,768 x 229,376 above allocated + U | 7,516,192,768 + U (0.8-1.6 GB) + about 0.5-1 GB between checkpoints | Each pass | Same as Nov 18. Three parts hold the same rows in flight, expected <= 197 KB/row; unmeasured on the judge. |
| DFlash fc multimem buffer | 536,870,912 | Lazy, after KV sizing | Same as every earlier run |
| `mem-fraction-static` 0.744 vs 0.72 | 0.024 x 137.3 GiB = 3.30 GiB | Static | **+3.3 GB vs Nov 18** |
| `mem-fraction-static` 0.732 vs 0.72 | 1.65 GiB | Static | +1.65 GB |

**Expected `over_stock_gb` for Nov 19:**
- **A + flags:** Nov 18 reading + 3.3 (± 0.5), i.e. about **-1.0..+0.6 GB** on the inherited Nov 18 estimate.
  - Worst-case model: about +1.1 GB.
  - Confidence: moderate. The +3.3 delta is solid; the baseline is unvalidated.
- **Replicas = 1:** Nov 18 + 1.65.
- **No replicas at 0.72:** Nov 18 + about 0.
- **B:** the same as A.

## What I could not verify

- The judge's peak with the pass bound. Nov 18 is the first reading, and the Nov 19 choice depends on it.
- Replica moves and the fill on 8 real ranks with real weights. Bit-equality of decode outputs with replicas against
  the plain bank beyond the op-level 8-rank test and the 4-rank e2e.
- Host time of three 10,928-row parts and of B's halves on the judge, and whether passes turn host-bound.
- That the 15,023-row part (payload exactly equal to capacity) behaves as read.
- pl42 (PL9q1 / PL9q3 with the Nov 19 flag set on the rig) had no status line yet.
- SASS-level behaviour, or that the device code is identical in behaviour to what earlier judge runs executed. Only
  source identity was checked, by earlier audits.
- Whether the judge's 32-user KV demand exceeds about 3.0M tokens without the host tier.
- I did not read the device code of `nvfp4_experts.cuh` / `verify_attention.cuh` line by line. I traced the replica,
  lending, weight-access, atomic and host-check paths, and relied on earlier audits and judge correctness passes for the
  rest of these unchanged kernels.
