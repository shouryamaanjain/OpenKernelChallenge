GO WITH RISKS: plan B (patch-PL9q12.diff 5192bda1 with layout D, 1 replica row, mem-fraction 0.7406)

Fresh audit b111, Nov 18 21:10 UTC. Read-only. Helper note: research/b111/replica-threads.md (replica fill vs. part
threads). CPU-only tools: research/b111/tools/.

## Findings, ranked by odds on the judge x cost

1. **Plan-B-only code paths that have never run on 8 real ranks or on the judge.** These are the main risk. They are
   new compared with plan A. Each can only crash or hang a check. None is a known defect.
   - **Replica rows R >= 1 have never run on the judge.** All 27 result JSONs show `layernorm_sp_expert_replicas`
     = 0 or absent.
   - **R = 1 on 8 ranks has run only in the kernel op** (8 simulated ranks, `rig/logs/replica-check-a..d.out`, R=1
     cases exact). It has never run in a full 8-rank server.
   - **SGLANG_SPEC_TP_SYNC now defaults to "rng"** (environ.py:1592): the per-step accept broadcasts are dropped
     under greedy decoding.
   - **The q12 tree has never cold-started with `cuda-graph-max-bs-prefill=2048`.** Its b104 attempts failed on rig
     memory. The JIT RMSNorm is captured up to 1,536 rows, and buckets 641-1,536 were never captured on the rig.
   - Each of these runs in all three checks (1 / 4 / 32 users cover the rows8, rows32 and wide kernel builds), so a
     failure is very likely caught before the scored run.
   - My odds that one of them stops a check: about 3-4%.
2. **Throughput:** plan B's expected throughput is at or above plan A's.
3. **The memory margin is comfortable; one helper's pessimistic number is wrong.**
   - The helper's forecast puts plan B at -1.8..-4.1 GB.
   - It added the row's +0.0116 to plan A's forecast but left out the pass-peak drop of PL9q12 against PL9q9 at
     layout D (-3.00..-3.26 GiB).
   - That drop is structural. The taps are projected per rank before the gather (`muse_spark.py packed_taps`,
     `dflash.py shard_projection`): 49,152 rows x (features x 8,192 -> 8,192) x 2 B, which is about 3 GiB. The pass
     bound also falls from 224 to 160 KiB per row (`layernorm_sp.py:418`).
   - My numbers are in section "Memory" below.
6. **Low, performance only.**
   - The replica table is learned once, from part 0 (rows 8,192-16,383) of the server's first SP prefill of at
     least 5,120 rows, and never refreshed.
   - That pass loses its overlap for one pass: 60 host syncs plus numpy planning. I timed the planning on the CPU at
     15.8 ms per layer, about 0.95 s in all (research/b111/tools/plan_time.py).
   - The cost falls on a single first-turn TTFT. That is negligible for the 2x TTFT rule.

## 1. Flags in code (VERIFIED)

- **Spellings.** All 12 flags exist in the patched tree.
  - The four new ones are at `arg_groups/fields/parallel.py:258` (part-tokens), `:267` (pull), `:274` (lend) and
    `:285` (replicas, `int`, default 0). They are listed in field_order.py:549-553.
  - The other eight are stock flags, accepted on Nov 18.
  - The judge already parses this field: Nov 18's launch_settings.new_defaults shows `layernorm_sp_expert_replicas: 0`.
- **The hook (`layernorm_sp_hook.py`) accepts exactly this combination.**
  - :23-29: 1 <= R <= 4 and lending required. Lending is on here.
  - :49-65: part-tokens 16,384 % 8 == 0, Muse, marlin, no unified memory, no DP attention.
  - :66-80: pull with part-tokens and chunk > 0, none of deterministic / cpu-offload / memory-saver.
  - :81-96: lending with Muse, marlin, no EPLB etc.
  - :109-119: 256 experts = 32 x EP8.
  - :179-189: marlin, prefill graph backend not FULL. Same as Nov 18.
- **What replicas need.** Lending, which needs `--enable-layernorm-sp`, the Marlin runner and the Hopper NVFP4
  expert kernel.
  - Rows are allocated at weight processing (`muse_spark_nvfp4_moe.py:154-171`, `pack_...(spare_rows=R)`): one 33-row
    bank per NVFP4 MoE layer.
  - The table is int32[33] (`REPLICA_TABLE_INTS = 1 + 8*4`; launcher verifies `{1 + MAXRANKS*RMAX}`).
- **R = 1 at 8 ranks.** I ran `plan_replicas` from the tree on the CPU (research/b111/tools/plan_sim.py; Zipf,
  uniform, 5,120-row source, degenerate "rank 0 only" routing).
  - It always gives 8 entries, one per host, bank row 32, host never the owner, the same output on repeat.
  - No R-specific branch (helper read: no division or modulo by R; kernel arrays sized by RMAX = 4).
- **The "early" path** (`REPLICAS_EARLY` in builds of 32 tokens or fewer) is a compile-time constant. Moves are
  decided per call on the GPU from the table, so a decode graph captured with count 0 sees the filled table at
  replay. The table and rows are static buffers allocated before capture (fp4_moe.py:579-592).
- **Did R = 1 run on the rig?**
  - **On snap-PL9q9, yes:** pl75 (1 OOM at rig capacity), pl75b 3/3, pl77 2/2, pl78 3/3 (208 requests).
  - **On the exact PL9q12 tree, no.** PL9q12 ran R = 2 (function ladder), R = 3 and 4 (84/84 each), and the
    running R = 3 long soak (soakc: 40 of 45 rounds clean at 21:07, 480 requests, no traceback, memory flat at
    17.3-18.6 GiB per rank).
  - I checked with a comment-blind code compare (research/b111/tools/codecmp.py) that these are the same code on
    snap-PL9q9 and PL9q12: the replica module, the expert kernel (.cuh x4 + op), lending, the pipeline and
    nvfp4/fp4_moe.
  - PL9q12's kernel is also code-identical to PL9q1's, which ran on the judge Nov 18 with an empty table.
  - Code differences q9 -> q12: pass bound 224 -> 160 KiB, BF16 by-expert threshold 8192 -> 4096, taps projection,
    drafter fc split and gather cap, JIT norm, /generate fast path, "rng" sync default.

## 2. Replica fill vs. three-part passes (helper read, spot-checked by me)

- **Which forward fills.** The first SP prefill with lending (at least 5,120 rows) fills every layer's table.
  - In a 49,152-row pass that is part 0: 16,384 rows, on the calling thread and the forward stream, which all parts
    share.
  - The source is the last 8,192 rows of part 0's all-gathered top-k ids, identical on all ranks, planned in
    integer-exact numpy.
  - Only one part runs Python at a time (semaphore hand-off). `filled` is published through that hand-off, so the
    parts cannot race.
  - The fill holds no collective. It copies owners' static weights through IPC views of rows 0-31, so ranks cannot
    disagree about entering anything.
- **Decode and verify cannot read a half-written table.** They run on the same stream after the pass. Within the
  fill pass nothing reads the table: lending uses the 32-row views, and calls over 1,024 tokens use the build without
  replicas.
- **Non-full first passes.** Prefill graphs (up to 2,048 rows) and capture never fill. Passes under 5,120 rows don't
  fill, and the table stays at count 0, so no moves. A single-part pass fills from its own rows. Worst case is an
  unrepresentative table, which costs performance only.
- **The `.cpu()` inside the fill** (muse_spark.py:1247) is the same host-sync kind that lending's per-layer
  `read_counts` already does on the judge.
- **Residual (inferred).** Moves count graph-padding rows, so ranks must agree on padded rows' routing as well as on
  real rows. Router inputs are replicated after the all-reduce, so they do.

## 3. Memory (my arithmetic)

### How the pool is sized (VERIFIED)
- The KV pool is resized after capture so that free memory = `pre_model_load_memory * (1 - f)`
  (`kv_pool_runtime.py:66-77`). On the judge pre ~= 137.85 GiB (stock startup_available 20.678 / 0.15), so
  0.01 = 1.38 GiB.
- Anything allocated before that resize only shrinks the KV pool. That covers the replica rows (weight processing),
  the drafter fc (`dflash.py:787-797`, __init__) and the outboxes (`muse_spark.py:2135-2149`, post_load_weights).
- The reading moves 1:1 with f. Judge check: U at f 0.78 read -3.9 against -9.4..-10.4 at 0.73.
- Allocated after the resize: the pass peak, and the fc gather buffer, which is lazily built on its first eager call
  (`triton_symm_mem_ag.py:451-453`, capped at 8,192 rows = 128 MiB by `dflash.py:796`).

### Is 0.7406 the right fraction?
- Before-resize growth against Nov 18 (PL9q1, f 0.72):
  - outboxes, 3 vs 2 parts: +0.625 GiB
  - drafter fc: +0.55 GiB
  - one replica row, 60 NVFP4 layers x 28,311,552 B: +1.582 GiB. The helper counted 62 layers (1.635 GiB); either
    way it is within 0.04 GiB.
  - the gather buffer: -0.375 GiB if it is built before the resize, 0 otherwise.
  - Total: +2.38..+2.76 GiB, against +0.0206 x 137.85 = +2.84 GiB of fraction.
- So the KV pool lands at Nov 18's level plus 0.1-0.5 GiB. The arithmetic 0.725 + 0.004 + 0.0116 = 0.7406 is right
  and slightly generous; it needs no change.

### Route A: from the Nov 18 4-user check (-6.6 at f 0.72, PL9q1, two parts)
- f term: +2.84
- pass peak, q12 D at 160 KiB (+6.07) against two parts at 224 KiB (+8.44..8.62; the b98 two-part rows are
  rescaled): -2.37..-2.55
- gather 512 -> 128 MiB, if after the resize: 0..-0.375
- Result: -6.1..-6.7.

### Route B: from your plan-A forecast (-3.3..-5.6)
- f term: +0.0156 x 137.85 = +2.15
- pass peak: -3.00..-3.26
- gather 768 -> 128 MiB: 0..-0.625
- Result: -4.15..-7.5.
- Your own conservative convention (plan A at -3.3, q12 - q9 = -2.35) gives -3.5 at the worst end.

### Predicted readings
| reading | central | 80% band | basis |
|---|---|---|---|
| 4 users | -6.3 GB | -4.5..-7.3 | the two routes above |
| 1 user | -6.3 GB | -4.0..-7.8 | 4-user reading +-1.5 |
| 32 users | -9.0 GB | -7.5..-10.3 | Nov 18's 4 -> 32 user offset of -3.0 |
| Full run | -6.3 GB | -4.3..-7.5 | Nov 18 full = 4-user check -0.2 |

- **1 user.** The first turn is 74,160 tokens, so even 1 user runs a full 49,152-row pass and our peak is about the
  same as at 4 users. Stock's 1-user peak is unmeasured. The same-build evidence goes the other way: build
  86cd9595's 1-user check read -1.6 against -0.2 in its full run (3a88d2c6).
- **Full run.** The rule limit is +2 GB, so the margin is about 8 GB.
- **P(a check reads above -1.5 GB):** about 3%, almost all of it the tail for unmodelled judge-only behaviour, since
  layout D has never run on the judge. A Gaussian at these bands gives under 1%. Plan A, by the same arithmetic
  (central about -5.3), is no safer.

## 4. Rules (VERIFIED unless marked)

- **Patch size and lines.** 399,821 B (<= 400,000), the same as `git diff` of wt-codex-q12 (sha identical). Longest
  added line: 120 characters.
- **File rules.** 36 files, all .py or .cuh under python/sglang/, none under model_loader. No renames, no binary
  changes, no non-ASCII added lines.
- **Workload keying.** No literal keyed to the workload or load levels (grep for 74160, 753, concurrency, users,
  judge, bench: none). The constants are arbitrary or measured and say so: SOURCE_ROWS 8192, gate 1536, cap 8192,
  threshold 4096.
- **Lossless.** A replica row is a byte copy of the owner's packed weights and scales. The kernel math is the same
  and each route is computed exactly once. Only the rank whose bf16 partial carries the route changes. That is the
  class lending already runs on the judge, and the gate sits at its floor:
  - decode KL is 0.008-0.017 in all 27 runs, against a bound of 0.035;
  - prefill KL is 0.042-0.062, against 0.11.
  - (Inferred) Replicas move this class into decode, so decode KL may rise slightly. There is a 2x margin.
- **State kept between calls.** The replica table is learned once from the first long prefill and kept for the
  server's life. Values are unaffected, like EPLB placement. I consider it a performance cache, not output state.
- **Hangs.**
  - The fill has no collective.
  - The pull exchanges time out after 300 s (`layernorm_sp_pipeline.py:152`, :267), so a rank that fails mid-pass
    turns a hang into a crash.
  - Remaining hang path: the 128 MiB gatherer fails to allocate on one rank before the symmetric-memory rendezvous.
    About 29 GiB is free after the resize, so this is negligible.
  - Rows are allocated at load: an OOM there is a startup crash, not a hang.

## Odds (inferred)

- **(a) A check stops the candidate:**
  - D or other shared code crashing on 8 ranks: about 6%
  - plan-B-only code: 3-4%
  - memory: about 3%
- **(b) The scored run is lost or invalid after all three checks pass: about 4-5%.**
  - generic crash or hang in the 90-minute run, including the unchecked 16-user rung: about 3%
  - correctness gate: 0.5-1%
  - memory over +2 GB: under 0.5%
  - plan-B-specific share: about 1%

## Flag values

- No change. 0.7406 restores Nov 18's KV pool and leaves about 4.8 GB to the cap at 4 users (about 2 GB even under
  your pessimistic conventions).
- Do not raise R. This run's reading is the first judge measurement of layout D and of a replica row, and the sizing
  of more rows depends on it.
