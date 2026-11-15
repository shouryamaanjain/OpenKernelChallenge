# Batch 63: decode expert replicas (R = 2): build plan for wt-j

**Labels:** V = read in wt-j at the cited line; M = measured earlier (log cited); E = estimate; I = inferred.

**Paths:**
- `K` = `python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts.cuh`
- `KL` = `.../nvfp4_experts_launch.cuh`
- `OP` = `python/sglang/kernels/ops/moe/muse_spark_nvfp4_experts.py`
- `LND` = `python/sglang/srt/layers/muse_spark/muse_spark_expert_lending.py`
- `NVM` / `FP4` = `.../muse_spark_nvfp4_moe.py` / `.../muse_spark_fp4_moe.py`
- `MS` = `python/sglang/srt/models/muse_spark.py`

**Phases:**
- **A:** the rows8 / rows32 builds, i.e. 1 and 4 users.
- **B:** the full build, i.e. 16 / 32 users, gated on its own rig numbers.

route_rows (prefill above 1,024 tokens) never replicates.

## Step 0 (CPU, ~1 h): pin the exact rule
- Add `assign_reference(ids, table, rank)` to `rig/analysis/decode_replica_sources.py`. The rule:
  - one pass over the table, most popular first;
  - a touched entry moves iff `D[host] + 1 < D[owner]` and the host has an untouched slot (lowest free bit).
- Popularity: the first N in {4,096, 8,192, 16,384} rows of one other conversation.
- Report the busiest-rank count at B = 1 / 4 / 16 / 32 for R = 2. Expected (M, RESEARCH_LOG Nov 15): 7.36 -> ~6.3
  at B = 1. The fixed-order pass already matched the full greedy (5.85 vs 5.79 at K = 4).
- Output: N for step 7, and the reference every test uses.

## 1. Storage

**Step 1: bank (`OP`:226-263).** `pack_muse_spark_nvfp4_experts(spare_slots=R)` allocates 32 + R rows at
`OP`:250-259, with the spare rows zeroed. Test: rows 0-31 byte-identical to today.

**Step 2: hook (`NVM`:148-176).**
- `experts_w13` / `experts_w2` and both scales become `[:32]` views of `experts_w*_bank` / `experts_w*_scale_bank`.
  The scale banks are the kernel scales plus R ones.
- Every current user keeps 32 rows (V):
  - lending, `LND`:150-152, 192, 205, 250, 327-330;
  - `FP4`:562-572;
  - `copy_or_rebind_param` keeps a view's storage (`layers/utils/common.py`:58-71).
- Per layer, an int32 `replica_table[1 + 8*RMAX]` (RMAX = 4):
  - `[0]` = the entry count, 0 = off;
  - then `id | host << 8 | row << 16`, most popular first, with row = 32 + k on its host.
- Flag off: bank = the plain tables, `replica_table = None`. Declare both attributes in `FP4.__init__` beside
  197-206.

**Step 3: peers without lending's scratch (`LND`:184-243).**
- Split `map_peers()` out of `prepare()`: lines 191-235 (IPC handles, `experts_w*_peers`, `experts_w*_scale_all`) plus
  the peer touch of 239-242, done into a 1-element temporary.
- `NVM`:175-176 calls `map_peers()` for replicas and `prepare()` for lending.
- The IPC pointer is the bank base. The mapping covers the owner's 32 rows (the view's numel, V).

**Memory:**
- 2 x 28.3 MB x 60 = **3.40 GB per rank**.
- It is allocated inside `load_model` (`model_executor/model_runner.py`:1270-1365).
- The pool is resized after capture from free memory minus `pre_model_load_memory*(1-mem_fraction_static)`
  (`model_runner_components/kv_pool_runtime.py`:59-77, V). So the replicas come out of KV, not on top of the peak
  that the +2 GB gate measures (I).
- KV: patch-U 3.60M -> 2.98M tokens (b59). **On W3 (+0.63 GB layout scratch) about 2.86M = 1.04x the 2.75M
  32-user live set** (E).

**Step 4: flag.**
- `decode_expert_replicas: int = 0` in `arg_groups/fields/parallel.py` right after `layernorm_sp_lend_experts`
  (260-268), and one line at `field_order.py`:551. `get_parallel()` exposes it unwired, as for lending (V, `NVM`:175,
  `MS`:1511).
- Validation in `layernorm_sp_hook.py`, mirroring lending:
  - requires `--enable-layernorm-sp`, in the branch at 28-31, because the popularity comes from SP passes;
  - joins the compatibility list at 34-49 (Muse, marlin, no EPLB, deterministic, cpu-offload or memory-saver);
  - `0 <= value <= 4`.

**Step 5: plumbing.**
- `KL`:
  - `ExpertOperands` (14-26) gains `replica_table`;
  - the checks at 39-41 use a `SymbolicSize rows` with 32 ≤ rows ≤ 32 + RMAX, and `[rows]` scales;
  - the table is checked as int32 `[33]`;
  - tensor-map `dims[2]` at 70 = `rows*NMT`, the only W-path host change;
  - `p.rep` is set at 90-104;
  - both entry points (122-140, 203-220) and the brace lists (159, 243) take it. The route-row entry ignores it.
- `OP`:279-334: a `replica_table=None` keyword. None passes `scratch.no_replicas`, a zero `[33]` added to
  `MuseSparkNvfp4ExpertsScratch` (`OP`:68-106). It must be allocated at load, since the first use may be under
  capture (`OP`:69-71).
- `FP4._forward_experts_kernel` (582-598) passes the banks and the table. Lending's calls (`LND`:288-298, 323-333)
  pass nothing.
- **Graphs:** everything is allocated at load. The maps (bank base, rows) and `p.rep` freeze at capture; the replica
  rows and table contents change in place. No new JIT variant (`OP`:109-119).

## 2. Popularity and the one-off build

**Step 6: observe.**
- Beside `_record_expert_load(routes.topk_ids)` at `MS`:1226 (`_forward_sp_experts_gathered`), add
  `replicas.observe(layer, routes.topk_ids)`: a `bincount(minlength=256)` added into a `[60, 256]` int32 GPU
  accumulator.
- Only while not built and not capturing; `rows_seen` is counted on the host.
- `routes.topk_ids` is the all-gathered routing (`MS`:1196-1206) and integer counting is exact, so the counts are
  identical on every rank (I, strong).
- Startup passes stay below SP's 4,096 rows: the prefill graph buckets are at most 2,048 (I; T6 checks).
- Lending's host counts (`MS`:1235-1237) exist only for passes of at least 5,120 rows: not used.

**Step 7: build, at the end of the forward that crosses N.**
- `if sp_active: replicas.maybe_build()` after the layer loop of `MuseSpark1xModel.forward` (`MS`:1576-1580).
- Every TP rank runs that forward with identical `rows_seen`, so all ranks fire together.
- On the current stream, after the forward's work:
  1. D2H the counts (one sync, once).
  2. Per layer, a stable argsort (ties to the lowest id). The top 8R experts go to hosts dealt round-robin, never the
     owner, as `host_map` does.
  3. One NCCL MIN/MAX all-reduce of the tables' 64-bit hash on the TP device group. On a mismatch, all ranks stay
     off.
     - No gloo object collective in the forward path: the scheduler uses the TP CPU group too (I).
  4. Per hosted k:
     - `bank13[32+k].copy_(experts_w13_peers[owner][local])`, the same for w2;
     - the scales from `experts_w*_scale_all[id]` (an exact fp32 round trip).
  5. `table.copy_()` per layer.
- Cost: a 3.4 GB pull, about 10-20 ms once (E).
- Before the build the count is 0, and decode takes the plain path. Its only cost is one `__ldg` issued with the ids.
- **No refresh in v1.** One conversation's first 16K rows is about as good as 25 conversations' prompts (5.78 vs 5.63,
  oracle 5.52; M, b59).
  - A refresh would reuse `maybe_build`. It is safe in stream order, since every rank switches in the same forward.
- If N is never reached, decode stays plain.

## 3. Per-step assign in the kernel

**Step 8: data.**
- `Params` (`K`:273-297): `const int* rep`.
- `Sched` (`K`:200-251), about 210 B:
  - `amap[NEXP]` (bank row per slot);
  - `lent` (own slots moved away);
  - `hg[RMAX]` / `ha[RMAX]` (hosted ids and their alias slots, NEXP = not moved);
  - full build only: `tmask[8]` and `rep[33]`.
- **The full build has about 0.8 KB of shared memory left** (I: 8,192 pairs, like the old route build's
  "231,632 of 232,448", RESEARCH_LOG Nov 15). Compile-check `K`:265 first.
- Helpers after `K`:256:
  - `replica_walk(tm[8], entries, rank)`: the step 0 rule. Counts are packed 6 bits each in a u64 and free masks kept
    in registers. It writes `amap` / `lent` / `ha`.
  - `local_slot(S, id, local_start)`: an own id gives its `lent`-masked slot, `hg[k]` gives `ha[k]`, anything else
    NEXP. It guards `(unsigned)id < 256`; lending writes -2.

**Step 9: A builds, decided in warp 0 before `__syncthreads` at `K`:1951.**
- Identity `amap` at `K`:1897.
- Loads, issued with `idv` (`K`:1874-1883):
  - lane j loads table entry j (32 = 8*RMAX);
  - rows8 already holds all 64 ids in warp 0 (`idv[0]`, `fid2`);
  - rows32 adds `ids[32j + lane]` for j = 1..7.
- Masks: 8 `__reduce_or_sync`, one per rank word. Then all lanes run `replica_walk` (uniform), and `__syncwarp`.
- **This is a pure function of the step's ids and a replicated table, so every rank decides the same.** Graph padding
  rows carry identical ids on every rank, and are computed anyway.
- The fill at `K`:1958 becomes `S.eid[i] = local_slot(...)`.
- Cost: about 0.3-0.5 us (E, M1).

**Step 10: every weight-addressing site gets `S.amap[e]` (V).**

| Site | Location | Note |
|---|---|---|
| `build_order` early unit | `K`:469 | e from `K`:463-465 |
| producer A base | `K`:763-764 | |
| producer W `tma_load3_ef` | `K`:797 | row `amap[d.e]*NMT + d.mt` |
| `warp0_schedule` | `K`:1826, `K`:1840 | |
| rows8 kernel-start loads | `K`:1915-1919, `K`:1932 | mask `(lm & ~lent) \| alias bits`, so the predicted units still follow `build_order`'s ascending slots |
| loader's staggered load | `K`:1941 / `K`:2027 | store the bank row in `stag2_e`; `early_e` is write-only |
| scale copy | `K`:2003-2005 | `p.gs1 + S.amap[j]` into slot j; readers `K`:1170 / 1180 / 1203 / 1230 unchanged |

- Nothing else reads weights by index:
  - the loader TMA (`K`:905-912) moves token tiles;
  - `pack_item`, `load_b` and the epilogues index slot-local scratch;
  - the combine follows `S.eid` (`K`:1667);
  - the `C_CNT1/2 + d.e` counters of an alias slot are otherwise idle;
  - the restore record (`K`:1003-1007) stores the alias slot, consistently.
- Lent routes get eid = NEXP: no rows written, none restored.

**Step 11 (phase B): full build.**
- `tmask` is zeroed at `K`:1897. The fill loops (`K`:1955-1959, 1964-1977) OR into it with a per-warp
  `__reduce_or_sync` and one `atomicOr`.
- The fill writes `le`, or the marker 33 + k for hosted ids. Warp 0 copies the table to `S.rep` before `K`:1951.
- After `K`:1986-1987, every thread runs `replica_walk` and fixes its own entries: markers become `ha[k]` or NEXP,
  lent slots become NEXP. Warp 0 writes `amap`.
- No new barrier: the count loop at `K`:1989 reads exactly the entries that thread wrote, `i = tid + k*NTHREADS` (V).
- W path: only `K`:797 and `KL`:70.
- **Needed:** yes. 16 / 32 users verify 128 / 256 tokens. The simulated saving there is the largest in absolute
  terms, -17.0 / -21.8 us per layer at K = 2 (M, `logs/decode-replica-bench.out`).

## 4. Tests (rig)

- **T1: reference properties** over 10^5 steps:
  - every route is computed once across the 8 ranks;
  - alias slots are untouched;
  - at most R hosted per rank;
  - the ranks agree.
- **T2: same tree, on vs off.**
  - Inputs: `rig/real/analysis/routes_night1.npy` windows at 8 / 32 / 128 / 256 tokens; 8 simulated ranks
    (`local_start = 32r`, bank = own experts + replicas) of distinct random packed experts.
  - Partials summed per token in fp32 in rank order.
  - Pass:
    - tokens without a moved route are **bit-identical**;
    - tokens with one are within rounding (lending's bar was 4.4e-3).
  - **Controls that must fail:** alias -> the slot's own row; the local scale; the owner keeps lent routes.
  - Count 0 must equal the old tree (`rig/tests/experts_tree_compare.py`).
- **Bit argument** (V, `K`:1119-1146, 1584-1628, 1758-1794):
  - A route's z row is arithmetic per (expert, token column): independent MMA columns, fixed per-warp K slices, the
    reducer summing warps 0-7 in order, and a per-expert scale.
  - The path and pass split (A, or W at 9+ tokens) depend only on the expert's own count, which a move keeps.
  - Other experts in the call only change which CTA runs which unit.
  - So z bits are unchanged, for moved experts too (identical bytes and scale).
  - What changes, only for tokens with a moved route: the combine's per-rank fp32 sum, its bf16 rounding
    (`K`:1778-1794) and the all-reduce grouping. This is lending's class.
- **T3: graph switch.** Capture with count 0, then fill in place: the replay equals eager "on".
- **T4: `compute-sanitizer`** memcheck + racecheck on T2's cases.
- **T5: 8-rank rig soak** (functional):
  - dummy weights at 1 / 4 / 32 users;
  - the -real variant, on vs off at temp 0;
  - **guard:** a rig-only overlay where block 0 writes a per-call hash of the full assignment, all-gathered and
    compared after every forward.
- **T6: trigger.** Per rank, `rows_seen` and the table hash: zero before the first request, and the same forward on
  every rank.

## 5. Rig measurements and go / no-go

- **M1:** `rig/bench/decode_replica_bench.py`, driving the real op and table.
  - Slowest of 8 ranks, graph x16, B = 1 / 4 / 16 / 32.
  - Measure on vs off vs the simulation's -11.2 / -18.4 / -17.0 / -21.8 us.
  - Overheads: count 0 vs the old tree, and a never-move table.
- **M2:** `rig/bench/experts_decode_real.py` per-expert cost, b = 8.65-8.86 us (M). It must hold within 2%, and a
  bank-row-33 unit must cost the same as a local one.
- **M3:** `memprobe.sh` `max_total_num_tokens` ≥ 2.80M. A 32-user rig soak: `cache_hit` ≥ 0.92, and no extra
  re-prefill. Otherwise R = 1 (1.7 GB).
- **M4:** `maybe_build` time.

**GO for phase A if:**
- M1 ≤ -7.8 us at B = 1 and ≤ -12.9 at B = 4 (70% of the simulation);
- overhead ≤ 0.3 us at count 0 and ≤ 1 us never-move;
- T1-T6 and M3 pass.

Then a check at `--users 1` (+1.6..+2.1% E, b59), read against the same night's parent. **Phase B:** GO if M1 at
128 / 256 tokens is ≤ -10 us.

## Patch size (E; new files cost their added bytes, modified files add context)

| File | Status | Delta |
|---|---|---|
| `K` | new | +5.0-6.0 KB (A) / +6.5-8.0 KB (A + B) |
| `KL` / `OP` / `LND` | new | +0.8-1.0 / +1.0-1.4 / +0.4-0.6 KB |
| new `muse_spark_decode_replicas.py` | new | +4.5-5.5 KB |
| `NVM` / `FP4` / `MS` | modified | +1.0-1.5 / +0.8-1.2 / +1.2-1.8 KB |
| `fields/parallel.py`, `field_order.py`, `layernorm_sp_hook.py` | modified | +1.4-2.0 KB |
| **Total** | | **A ~16-20 KB; A + B ~18-22 KB** |

- W3 is 378,039 B, which leaves 21,961 B: A fits, A + B is at the edge.
- Cuts (b60-b62):
  1. c2, the env kill switches: -2,250 B.
  2. The replicated o_proj (B2), about -5.5 KB, if B2 does not win.
  3. Item e, the HiCache run-copy: -2,081 B, only if T ships.
- Tests, benches and the debug guard stay rig-only.
- The kernel files are byte-identical in wt-j and snap-U1 / V4 (b62). The Python hunks need rebasing onto wt-i.

## Top risks
1. **KV at 32 users:** about 1.04x the live set (E). Each eviction costs a 16K re-prefill, about 0.55 s. M3 decides;
   R = 1 is the fallback.
2. **Silent wrong results** if ranks disagree (a route run twice or never). Mitigations: the build-time NCCL hash, T5's
   guard and T2's controls. The unproven link is cuBLAS router determinism across ranks (b59).
3. **Prologue latency at 1 user**, before the first TMA. The budget is ≤ 1 us per layer; 1 us is about 0.55% of the
   step.
4. **The full build's shared-memory margin** (about 0.8 KB, I) and the 32-slot invariants: uint8 `eid`, `prevr` + 64,
   the counter sets, and the rows8 ascending-order prediction.
5. **Patch size** for A + B.
6. **The trigger never fires** on short-prompt traffic: no gain, no harm.
7. **The one-off 3.4 GB pull** inside a prefill forward: about +10-20 ms of TTFT once (E).
