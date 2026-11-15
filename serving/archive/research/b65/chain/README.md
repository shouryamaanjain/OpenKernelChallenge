# Rig validation chains for V5 and W3 (written Nov 15 ~21:30 UTC, NOT run)

- `chain_V5.sh`: V5 = wt-j (patch-V4 + route rows v2 + E1 + E2) + diet items a / c / c3 / c4 (`research/b65/diet/V5.diff` on wt-j). Lending only, rebalancer kept.
- `chain_W3.sh`: W3 = snap-W2 + route rows v2 + diet item b (`research/b65/diet/W3.diff` on wt-i, frozen 21:43 UTC; no comment trim). Lending and the replicated o_proj, no rebalancer.
- `chain_lib.sh`: shared helpers (verdicts, kernel steps K1-K10, static checks, log parsers). Sourced, not run.

```
FLAGSET="<full flag list of the planned judge run>" research/b65/chain/chain_V5.sh /work/serving/snap-V5 > rig/logs/chain-V5.out 2>&1
FLAGSET="<...>" research/b65/chain/chain_W3.sh /work/serving/snap-W3 > rig/logs/chain-W3.out 2>&1
```

**Arguments and env:**
- The tree path may be a host or a container path.
- `FLAGSET` is the whole flag list the check will get, as `--flag k=v` pairs or plain flags. Without it, `K0-flags` FAILS.
- Optional switches: `SKIP_KERNEL=1`, `SKIP_SERVER=1`, `MEMCHECK_EXTRA=0` (drops K9 / K10), `RUN_EPLB_SOAK=0` (V5),
  `RUN_BLIND=1` (W3, adds the blind dummy control), `NAME` (changes the tags).

**Outputs:**
- Every step prints its rule and a line `>>> STEP VERDICT rule`.
- Per-step logs go to `rig/logs/chain-<N>-*.out`.
- The summary and an OVERALL line go to stdout and `rig/logs/chain-<N>.done`.

**Verdicts:**
- PASS and FAIL.
- RIG-OOM: CUDA OOM on the shared 80 GB GPU. Inconclusive, not a code finding.
- SKIP and INFO.

**Wall time (estimate):** about 2.5 h for V5 and 3 h for W3. K8-K10 under memcheck take most of the kernel part.

**GPU lock:** handled as in the existing chains. Every step takes `/work/.gpu.lock` itself (launch.sh, `moe_bench.hold_gpu_lock()`). A chain-wide flock would deadlock against launch.sh. Each runner first calls `ctl.sh stop`, which kills any sglang server in okc-serve.

## Found while writing (relevant tomorrow)

1. **Item a already breaks the rebalancer pair.**
   - `logs/eplb-vW2.out` (20:55): launch B `--init-expert-location` fails with "Muse Spark does not support --init-expert-location".
   - So W2's standard validation (running now) will show `eplb: launch b failed`. That is diet item a, not a regression.
   - V5 has item a too, so `run_eplb.sh` cannot pass on V5 either.
2. **The 16K memory squeeze predates W2.**
   - snap-U1's 16K dummy step (`oxU1`) and snap-V4's (`xV4`) logged the same 1.25 GiB OOM warnings on 3 and 2 ranks.
   - They recovered only by releasing allocator caches. W2 (more loans per stage: 55 vs 29) tipped it over.
3. **"flag off equals snap-R1 bit for bit" cannot hold on a layout tree.**
   - The check is in lending_chain10.sh and overnight_nov15.sh.
   - With the one-launch layout, rows whose expert changes kernel path change by rounding (K1: up to 1.3e-3).
   - S2 replaces it: first layer vs snap-V4, plus the bitwise count as INFO.

## Memory (rig problem a)

### What one rank holds

Source: `logs/sppair-tp4-e128h64-oxW2/server-b.log`, written by overnight_nov15.sh line 25 → `oproj_chain8.sh W2` step 3.

**Setup:**
- snap-W2, dummy `-e128h64`, 4 ranks on GPU 0 (79.18 GiB).
- Both flags and forced lending.
- `CHUNK=16384 PGM=2048 MAX_TOTAL_TOKENS=60000`, decode graphs up to 32.

**There is no server-a.log.** The step uses `REUSE_A=-p2x`. Its reference is `sppair-tp4-e128h64-p2x/server-a.log`: snap-N1, no flags, 200K-token pool, 27.66 GiB free at ready.

**Units:** sglang's "GB" are GiB. The values are GPU-wide, since all ranks share the device.

| Phase (log line) | Free before → after | GPU-wide | Per rank |
|---|---|---|---|
| contexts, NCCL, other processes | 79.18 → 75.22 | 3.96 | ~0.7 (+1.11 GiB in non-rank processes, per the OOM message) |
| target weights, incl. W2's o_proj replica, lending scratch, 0.43 GB route-row scratch (experts aliased by RIG_SHARE_EXPERTS) | 75.22 → 35.53 | 39.7 | 9.9 |
| draft weights | 35.90 → 23.65 | 12.25 | 3.06 |
| KV pools, 60K tokens (fp8 target + bf16 draft) | 23.65 → 22.27 | 1.38 | 0.35 (24 KiB per token GPU-wide) |
| prefill graphs ≤ 2,048 rows (42 sizes) | 21.89 → 17.38 | 4.51 | 1.13 |
| target-verify graphs, bs ≤ 32 | 17.39 → 16.45 | 0.94 | 0.24 |
| draft-verify graphs, bs ≤ 32 | 16.44 → 14.05 | 2.39 | 0.60 |
| DFLASH sampling rehearsal (bs 32: 32 × 8 × 202,048 fp32; peak 611 MiB per rank) | 14.05 → 12.59 | 1.46 | 0.37 |
| **free at ready** (`available_gpu_mem`) | | **12.59** | 3.15 |

Within the prefill graphs, the 2,048-row SP capture alone took 2.73 GiB. The first non-SP size (960 rows) took another 1.53 GiB.

### The failure

The OOM hit the second 16,384-row pass, from the 20,000-token prompt. The first pass had passed.

**What failed to allocate:**
- The patch's own exit gather of the 5 DFlash taps: `[16,384 × 40,960]` bf16 = 1,342,177,280 B = **1.25 GiB per rank** (`muse_spark.py` → `layernorm_sp._gather`).
- The hidden gather is another 0.25 GiB per rank.

**State at the OOM:**
- Per process: TP0 19.09, TP1 20.34, TP2 20.34, TP3 17.98 GiB.
  - TP3 = 15.40 allocated + 1.41 reserved-unallocated + 1.17 non-PyTorch.
- 0.32 GiB free.
- Static part per rank: (79.18 − 1.11 − 12.59) / 4 = 16.37 GiB.
- TP1 and TP2 had passed the gather, so one 16K both-flags pass holds 20.34 − 16.37 = **3.97 GiB per rank**.

**Shortfall:**
- TP0 and TP3 still needed 1.25 GiB each: 2 × 1.25 − 0.32 = **2.18 GiB short** at that instant.
- If all four ranks peak alike: 4 × 3.97 = **15.9 GiB needed vs 12.59 free** (3.3 GiB short).

**Target:** free at ready ≥ 16.0 GiB for the dummy 16K steps. The chains print it (`S*-mem` INFO).

### What the layout adds

Route-row scratch per rank, from wt-j's `muse_spark_nvfp4_experts.py`:
- `inter` + `zbuf`: 2 × 2 × 20,481 × 4,096 × 2 B = 671 MB.
- Two tile buffers: 2 × (20,480 + 3,024) × 8,192 B = 385 MB.
- Total 1.056 GB, vs 0.427 GB before: **+0.629 GB = +0.586 GiB per rank**.
- It is allocated with the weights, before KV sizing, so 4 ranks have **2.34 GiB less** free at ready.

**W3 at the old knobs:** 12.59 − 2.34 = 10.25 GiB, about 5.7 GiB short of the target.

### Knobs

| Knob | Changes a compared pass? | Gain (GPU-wide) |
|---|---|---|
| `--max-total-tokens` 60K → 40K (dummy) / 50K (real-like) | No. The pool size moves KV slots, not values: V4's 16K pair at 60K was bit-identical to N1's dumps at 200K. Needed: 37,199 / 49,223 tokens incl. the 151-token warm-up. | 0.46 / 0.23 GiB. Too small alone. |
| `--mem-fraction-static` (MEM_FRAC) | — | **0.** The pool is `min(profiled, --max-total-tokens)` (`kv_cache_configurator._apply_token_constraints`). With the cap binding, the fraction allocates nothing. It is not a rig knob. |
| aux dump size / chunking | — | **0.** The 1.25 GiB is the patch's gather, not the rig's. The shim only copies the gathered tensor to the host (rank 0). Chunking it would change the code under test. |
| prefill graphs 2,048 → **640** rows (`PGM`) | No. See the note below the table. | est. **3.4 GiB** (the SP captures 1,024-2,048 and part of the non-SP pool) |
| decode graphs 32 → **8** requests (`--cuda-graph-max-bs-decode 8`, appended after launch.sh's 32) | No. The pairs decode one request at a time, and the bs-1 graph is the same. The flag also sizes the sampling rehearsal (bs = min(decode rows / 8, max running)). | est. **3.0 GiB** of the 4.79. The rig's own runs at ≤ 8 (sp-tp4g2-*, sp-tp4b-*): verify graphs 0.29-0.87 GiB, rehearsal peak 162 MB per rank. |

Why the prefill ceiling changes no compared pass:
- The compared passes are 12,000, 16,384 and 3,616 rows, which are eager at any ceiling.
- The 616-row tail pads to the 640 graph in both cases: the capture list is filtered by the ceiling (`generate_prefill_cuda_graph_batch_sizes`).
- The decisive checks use passes of ≥ 8,192 rows.

**Result for the 16K pairs:** 0.46 + 3.4 + 3.0 ≈ 6.9 GiB.

| Step | Free at ready (estimate) |
|---|---|
| W3 dummy 16K | ≈ 17.1 GiB |
| W3 real-like 16K (from U1's 14.44) | ≈ 18.7 GiB |
| V5 dummy 16K (from V4's 14.05) | ≈ 18.6 GiB |
| V5 real-like 16K (from V4's 14.87) | ≈ 19.1 GiB |

**If a 16K step still OOMs, it retries once:**
- prefill graphs to 256 rows (the 616 tail then runs eagerly, which no decisive check uses; V5 S5's greedy check becomes INFO);
- decode graphs for 1 request;
- estimated +1.3 GiB.

A second OOM is reported as RIG-OOM.

**8K real-like pairs:**
- V4's lending b ran at 11.89 GiB free with a 200K pool and no warning. U1 with both flags: 11.46 GiB.
- The layout's −2.34 GiB is offset by a 100K pool: +2.3 GiB at 21-24 KiB per token. The 4 prompts are 36,396 tokens.

**Soaks** (8K chunks, 16 × 3 × 20,000 tokens):
- W2 with both flags ran at 4.60 GiB free with zero OOM warnings. V4 with lending: 6.06 GiB.
- With the layout these become 2.26 and 3.72.
- The knobs that keep everything the soak tests:
  - decode graphs ≤ 16: concurrency peaks at 16 (logged), so every batch replays the same graph size as with 32. Est. 1.5-2.4 GiB.
  - pool 400K → 380K: peak use was 0.88 × 400K = 352K. 0.46 GiB.
- Expected free: 4.2-5.1 (both flags) and 5.7-6.6 (lending).
- On OOM, the soak retries once with a 360K pool.
- Prefill graphs stay at 2,048 rows, as on the judge: later-turn SP batches of 1,024-2,048 rows run in graphs.

**Unchanged:** the TP1 pair and smoke, and the flags-off 4-rank soak (V4: 27.3 GiB free).

## Rebalancer steps (rig problem b)

### W3 (item b)

**Skip these:**

| Script | Why it cannot run |
|---|---|
| validate_tree.sh line 12 (`run_eplb.sh`) | `--enable-eplb` / recorder flags assert at startup (`ExpertLocationMetadata is required`) |
| `run_eplb_soak.sh`, `soak_eplb_stop_rule.sh` | the same startup assertion |
| `test_eplb_swap.py`, `bench_eplb_swap.py` | ImportError: swap.py is deleted |
| `run_place_pair.sh` | the placement is silently ignored, so it compares two identical runs (a vacuous PASS) |
| shim `RIG_EPLB_MIN_GAIN_PERMILLE` / `RIG_DUMP_PLACEMENT` | never fire |

**What replaces them:**
- **K0-tree:** swap.py and the recorder min-tokens flag are gone, so the tree is a b tree.
- **K0-flags:** `FLAGSET` must contain no flag of the rebalancer family. On a b tree those assert, are rejected by argparse, or do nothing:
  - `enable-eplb`, `eplb-*`
  - `expert-distribution-recorder-*`, `enable-expert-distribution-metrics`, `expert-balancedness-report-mode`
  - `init-expert-location`, `ep-num-redundant-experts`, `ep-dispatch-algorithm`
  - nothing lending refuses either: `enable-deterministic-inference`, `cpu-offload-gb`, `enable-memory-saver`.
  - It must also contain enable-layernorm-sp, the lending flag and the replicate flag.
- **S2:** the flags-off forward, first layer, against snap-V4 (pre-b). b removed the expert-location lookups from Muse's forward.
- **The lending steps:** they cover the load balancing that replaces the rebalancer.

No "passing `--enable-eplb` fails cleanly" step is included. It is not needed on the judge.

### V5 (item a, no item b)

- `run_eplb.sh` launch A works: W2 has item a and ran 12 rebalances with 0 tracebacks. Launch B refuses to start (finding 1). So the bitwise A/B equivalence cannot run.
- S9 runs `run_eplb_soak.sh` instead, as in `soak_eplb_stop_rule.sh` at threshold 0.999. It shows the wiring still works under load with the new layout (requests complete, at least one rebalance). It gives no bitwise equivalence.
- Lending refuses `--enable-eplb`, so V5's judge flags cannot carry it. K0-flags enforces that, and that the replicate flag, which V5 lacks, is absent.

## Steps: what each proves, and what the rig leaves unproven

**Unproven in every step:**
- **8 ranks vs 4.** The rig runs 4 time-sliced processes on one H100, NCCL over the NET transport, lending's CUDA-IPC pulls as same-GPU copies, and the o_proj all-to-all among 4 ranks.
- **Real routing imbalance at 8 ranks.** The rig uses random routing with forced loans (`RIG_LEND_MIN_ROUTES=1`, borrower charge 0). The judge uses the 512 / 512 constants.
  - At 16K chunks a rig rank sees about 32K rows (2 launches); a judge rank sees about 16K (1 launch, 2 on hot ranks over 20,480).
- **H200 vs H100.** Same 132 SMs, shared memory and L2; different bandwidth and timing. Cross-CTA ordering and stream-overlap races depend on timing, and memcheck cannot see them.
- **Judge memory.** 141 GB per GPU at mem-fraction 0.78, one rank per GPU, ~3M-token KV, host tier 80, the over-stock gate. On the judge the scratch costs about 115K KV tokens per GPU.
- **Real weights.** 60 layers, real routing and scales.
- **Decode beyond 16 concurrent requests.**
- **Startup time.**

| Step | Proves | Also unproven |
|---|---|---|
| K0 | The tree is the intended stack. The shim's source edits find their anchors, which saves a failed launch. The flag set is admissible. | That the judge reads FLAGSET as written |
| K1 | The expert op equals snap-V4's on 29 cases in a fixed order (multi-launch, masked ids as lending makes them, no local route, decode-size calls in between). Rows differ only for experts that change kernel path. | Other routings; timing |
| K2 | Every route-table field equals numpy (launch filled to its last row, route-less token opening a launch, one expert on 20,000 rows). Scratch is restored after both clean-up sequences. | Graph replay interleavings |
| K3 | Lending mask, histogram and pack kernels equal torch (2,192 comparisons) | — |
| K4-K6 | Lending numerics with distinct tables and scales per simulated rank: 4 ranks at 8K and 16K, and 8 ranks on recorded routing with the tree's plan. Rounding only. | The IPC pull and its stream order (single process) |
| K7 | K4-K6 can see a wrong scale lookup (must be WRONG) | — |
| K8-K10 | memcheck finds no invalid access in the expert kernel, the route-row layout (16K / 20K calls) or the lending kernels. Only the 20 known cuGetProcAddress errors. | racecheck and synccheck (not run); cross-CTA ordering |
| S1 | Same-tree lending on vs off on real-like weights, 8K chunks plus a 6,000-row pass at the floor: lent rows differ by rounding. The loan count is checked, so the PASS is not vacuous. | Plan constants, 8 ranks |
| S2 | The layout's server-level numerics with flags off vs snap-V4: first layer, rounding only (for W3 also item b). INFO: how many dumps stay bit-identical. | Bitwise identity (not expected) |
| S3 | NEGATIVE CONTROL: S1 sees a wrong borrowed expert | — |
| S4 | The scale exchange at server level (sign scales ±1), plus the wrong-scale control | Scale exchange at 8 ranks |
| V5 S5 | 16K chunks with forced lending: no crash or hang at 4 ranks. Dumps of ≥ 8,192 rows are within 0.02 of N1's, and greedy tokens are equal. The dummy's experts output ~0, so this checks plumbing. | Expert values (S6 covers them) |
| V5 S6, W3 S9 | Expert path, lending and layout (W3: plus the replicated o_proj) at 16,384-row passes on real-like values vs snap-R1. First layer: rounding (V5), or at most 10% tie flips (W3). | 8-rank loans at 16K |
| W3 S5 | The replicated o_proj on real-like weights (≤ 10% tie flips), plus the wrong-rank-order control (≥ 90% off) | Rank order among 8 ranks: the control shows that order matters at 4 |
| W3 S6 | Both flags and lending together at 8K vs flags off | — |
| W3 S7 | Dummy 8K o_proj plumbing (attention values are real). The dummy is blind to rank order, so `RUN_BLIND=1` is INFO only. | Rank order (S5 covers it) |
| W3 S8 | The step that ran W2 out of memory: 16K, both flags and lending, vs N1, first layer. | Same as V5 S5 |
| V5 S7, W3 S10 / S11 | Multi-turn concurrency, 48 / 48 requests, with lending (W3: and both flags), SP graphs to 2,048 rows, 8K eager chunks | 32 users, 74K-token turns, host-tier load-backs |
| V5 S8, W3 S12 | validate_tree.sh minus the rebalancer pair: TP1 greedy pair vs wt-next (flags off), TP1 smoke, 4-rank flags-off soak with SP graphs to 8,192. memcheck is K8. | — |
| V5 S9 | The rebalancer wiring still runs under load with the new layout | Bitwise equivalence (impossible with item a) |

Not repeated here: `warmup_check.sh`. The communicator warm-up is unchanged and was not a multiplier.

## Run tags

| Chain | Tags (prefixed by the runner: `sppair-tp4-...`, `vattn-...`, `pair-tp1-...`, `eplb-soak-...`) |
|---|---|
| V5 | `-qV5 -qcV5 -gV5 -gcV5 -xV5 -v516 -lendV5 -cV5` |
| W3 | `-qW3 -qcW3 -gW3 -gcW3 -pW3 -pcW3 -rW3 -oW3 -oxW3 -w316 -bothW3 -lendW3 -cW3` |

**References read, never written:**
- `hid/rr2`
- `hid/sppair-tp4-e128-real-qV4-a`
- `hid/sppair-tp4-e128-real-r16-b`
- `hid/sppair-tp4-e128h64-p2x-a`
- `logs/sppair-tp4-e128h64-p2x/rec-a.json`

## `# CHECK` items (guesses, marked in the scripts)

1. **Default tree paths:** `/work/serving/snap-V5` and `/work/serving/snap-W3`. Pass the real path as `$1`.
2. **rig/hid/rr2 provenance:** dumped by snap-V4 at 18:04 (`logs/rr2-dump.out`, RESEARCH_LOG 18:10). No command line was logged.
3. **K6's flags** (`--ranks 8 --routes .../routes_prompt_night1.npy --keep-plan`) are reconstructed from the log text.
4. **Launch-size marker:** `_MAX_ROWS_PER_LAUNCH = 20480`. If MAXM is lowered to 16,384 (b63 option), change the marker. The scratch would then be +0.42 GB per rank instead of +0.63.
5. **`ep-dispatch-algorithm`** is in the forbidden family by reading, not by a test.
6. **Memory gains are estimates** from GPU-wide free-memory deltas. Read the `S*-mem` INFO lines against the targets: ≥ 16.0 GiB (dummy 16K), ≥ 14.5 (real-like 16K), ≥ 4.6 (8K pairs, soaks).
