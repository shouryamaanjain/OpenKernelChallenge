GO WITH RISKS: the flags are right token for token.

Fresh audit b112, Nov 19 ~03:20-04:05 UTC. Read-only. Only file written besides this one: research/b112/planner_cpu.py
(a CPU check of the replica planner at TP8).

## Findings, ranked by (odds on the judge) x (cost)

### 1. The judge very likely answers an exact resend of a scored run with "duplicate" and does not run it (about 75%)
- **Evidence (verified):**
  - `content_hash` is deterministic over patch + flags + users, not mode: check cc7eaf9b (default 16 users) and
    scored run 04114142 (Nov 18, PL9q1, same flags) have the same hash 3844d23c...; the same patch and flags at
    4 users (61fae6f0) or 32 users (0bfb9276) hash differently. `payload_ref` is keyed by that hash.
  - Kernel track: `muse_bf16_proj/scratch/runs29/v107.json` resent an already-scored file. It got
    `status: "duplicate"`, `duplicate_of: 54b993c6...` and `result: null`. The `okc` binary (shared by both tracks)
    contains "the same code already ran; its result stands", and every serving job JSON carries `duplicate_of`.
- **Why it is not certain:** 04114142 (a run) was NOT marked a duplicate of check cc7eaf9b, so dedup is at least per
  mode. Run-vs-run dedup on the serving board has never been observed.

### 2. Four rows on eight ranks fill the replica table completely, a state that has never executed anywhere (about 2% crash or hang; caught by the checks)
- **What is new:**
  - R = 4 x 8 ranks = 32 entries = all 32 lanes of warp 0, so `REPLICA_TABLE_INTS` = 33 is exactly full.
  - On the judge tonight R = 1 gave 8 entries.
  - The rig ran R = 4 only at TP4 (16 entries). That covers pl97's 84/84, b105-two4 (3/3 rungs), b105-soake and
    b105-soakd (20/20 rounds each, layout D). Those are clean, on the same files as wt-codex-q12 (sha-checked).
  - The rig cannot run lending at 8 ranks (pl81: 16 experts a rank), so nothing has run there.
- **Code reading:**
  - Nothing depends on the entry count:
    - `rep_e = __ldg(p.rep + 1 + lane)` stays inside the 33-int table for every R.
    - The ballot is guarded by `lane < nent`.
    - `ha`/`hg` hold k < RMAX = 4 bytes and lanes.
    - `alias_row` maps idle bytes (NEXP) to no expert.
    - `CHECK_HOST(rows <= NEXP + RMAX)` holds: 36 <= 36.
    - Bank-row offsets stay below 2^31 (35 x 18.9 MB).
  - A free alias slot always exists: a move needs counts[host] + 1 < counts[owner] <= 32, so free = 32 - counts[host] >= 2.
  - The kernel binary is the same for R = 1 and R = 4. Only the data differs.
- **CPU planner (verified, research/b112/planner_cpu.py):** `plan_replicas` at TP8 / R = 4 on 12 random routings
  (uniform to Zipf 1.4, 101-8,192 tokens) gave:
  - always 32 entries;
  - a host never the owner;
  - rows 32..35, contiguous per host;
  - every expert at most once;
  - deterministic;
  - the entry encoding round-trips.
- **One-time host planning:** worst 29 ms per layer, about 1.8 s per server at R = 4 against 0.7 s at R = 1. This
  agrees with Astra's 1.15 s. The TTFT gate is far away (first-turn TTFT is 0.35-0.43 of stock's), so the cost is only
  the small 1-user throughput hit Astra already counted.
- **Inferred, not measured:** `replica_moves` is a serial warp-0 loop over the routed entries before every call's
  schedule. At R = 4 it can be up to 4x the iterations of R = 1, worth about 0.5-1 us per call per layer, so about
  0.3-0.5% of a 1-user decode step. Check research/b113's numbers for it.

### 3. Memory: comfortable for the cap and the rule (a check over the cap about 3-5%; full run over stock + 2 GB under 0.5%)
- **Rows sit inside the static fraction (verified):**
  - `pack_muse_spark_nvfp4_experts(spare_rows=R)` allocates them at weight loading (muse_spark_nvfp4_moe.py:154-169),
    before KV sizing.
  - The pool is sized, and resized after capture, to leave `pre_model_load_memory x (1 - f)` free
    (kv_cache_configurator.py:3007, kv_pool_runtime.py:73-77).
  - pre_model_load_memory = 137.30 GiB ("Load weight begin. avail mem=137.30 GB", min over ranks).
- **Arithmetic:**
  - +0.0348 of fraction = +4.778 GiB reserved.
  - Three more rows = 3 x 60 x 28,311,552 B = 4.746 GiB (the scales are inside the 1,152-B granules).
  - So the KV pool grows by +0.03 GiB (about +4k of 3.02M tokens). **0.7754 keeps tonight's pool to within 0.15%.**
- **Unit:**
  - RULES says "each 0.01 is about 1.4 GB", which is 0.01 x about 140 GiB. So the judge's "GB" is most likely GiB,
    as in SGLang's logs.
  - Nov 16 S2 (0.73, -10.4) to U (0.78, -3.9): +6.5 observed, against +6.87 for GiB and +7.37 for decimal GB.
    Weak support for GiB.
- **Predicted readings (central, +-0.5):**
  - Checks at 1 / 4 / 32 users: **-4.1 / -3.2 / -2.9** (if decimal GB: -3.8 / -2.9 / -2.6).
  - Full run: **-3.1** (-2.8).
  - Transient headroom left: 0.2246 x 137.3 = 30.8 GiB. Tonight's transient sits only about 1.85 GiB above stock's,
    which is at most 20.7 GiB, so there is no OOM path.
- **P(any check above -1.5):** about 3-5%. The binding check is 32 users, with 1.1-1.4 of margin. The same
  configuration's readings spread 0.2-1.2 across runs.
- **P(full run above +2):** under 0.5%. It needs +4.8 beyond the prediction. Rows add no transient.

### 5. Rules (verified)
- CAND changes only `mem-fraction-static` (0.7754 < stock 0.85, counted by the memory reading) and
  `layernorm-sp-expert-replicas` (4 <= the hook's limit of 4).
- Replicas are exact copies of the expert weights and scales. Only the summing rank changes, which is the same class
  as R = 1, already accepted.
- The correctness gates have been flat across all 31 jobs (prefill KL 0.041-0.062, agreement 0.94-0.96 / 0.97-0.98).
- Nothing is special-cased to the workload: the table comes from the first pass's own routing.
- Patch: sha256 5192bda1bf1dc3cf3ea3..., 399,821 B, 36 files, all under python/sglang/, none under model_loader/, no
  renames or binaries, longest added line 120 characters.
- `git diff` of wt-codex-q12 has the same sha.

## Flags, token by token (verified)
- The flags of the Nov 19 scored run (24 argv elements) equal all 12 `launch_flags` of judge-8fe555e7.json (score
  2.7543).
- The candidate differs from them only at element 9 (`mem-fraction-static=0.7406` -> `0.7754`) and element 23
  (`replicas=1` -> `4`).

## Numbers
- **Candidate memory:** checks -4.1 / -3.2 / -2.9 (decimal-GB reading: -3.8 / -2.9 / -2.6), full run -3.1 (-2.8).
- **P(crash, hang or gate in a check on the new TP8 R = 4 path): about 2%.**
- **P(the candidate's full run crashes, hangs or is flagged after clean checks): about 2-3%** (16 users is unchecked;
  Nov 16 precedent).

## Verified vs inferred
- **Verified:**
  - the flag tokens, shas and patch facts;
  - content-hash equalities across jobs;
  - the kernel-track duplicate JSON and the CLI strings;
  - where rows are allocated and how the pool is sized;
  - the planner invariants and timing on the CPU;
  - snap-PL9q12 equals wt-codex-q12 on the replica, kernel and model files.
- **Inferred:**
  - that the serving judge dedups run against run;
  - GiB against GB in `over_stock_gb`;
  - all odds;
  - the per-call cost of the move loop;
  - that the full-table path at TP8 behaves like the 16-entry path at TP4.
