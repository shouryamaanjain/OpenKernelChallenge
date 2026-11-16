# Batch 77 job C: the 16-m-tile stage at 128 tokens (batch 24's open candidate), brought up to date on snap-X13

**Labels:** R = read in snap-X13 (`nvfp4_experts.cuh` = cuh); C = compiled here (route_rows build, the JIT's own
flags); M = measured earlier (log or file named); E = estimate / inference.

**Files** (under `research/b77/wpath/`):
- `fill_sim.py` / `.out`: passes, units, stages and bytes on recorded routing;
- `src_x13/`, `src_w16/`, `w16*.diff`, `tools/`, `build/`, `sass/`: compile study (helper);
- `stage/stagerep3.py`, `stage/clockprobe3.py`, `stage/configs_c.txt`: the replica with 3-slot support, modules
  pre-built.

**For the record:** under the 700 W cap the stage's floor is about 144 ns per route at full passes (M, `rig/stage_b`
`clockprobe.log`: 790 ns per 128 x 128 x 128 stage sustained with DRAM-streamed weights). At the real fill (0.956,
below) it is about 150 ns. So the whole remaining headroom of the expert stage is **220 -> ~150 ns per route at
best (x0.68)**, and only the part outside the stage loop is really open.

## Verdict

**The candidate compiles clean and is ready for the two GPU measurements.** Gate 0 passed after a one-line fix.

**Registers (C):** dropped into the route_rows build as is, `run_w<128>` with two m-tiles per warp spilled inside its
stage loop: 45 local accesses per stage, 1,032 / 1,576 B of spill stores / loads.
- **Cause:** the A path's `uint4 bq[8][2];` (cuh:1574) is written only conditionally. ptxas then carries its undefined
  registers live around the whole consumer loop: 64 registers pinned through every W unit. The SASS shows R6-R22 and
  R152-R155 spilled with no definition anywhere.
- **Fix:** `uint4 bq[8][2] = {};`. It is behaviour-neutral, because the first unit of every A run always calls
  `load_b` (`key_prev = -1`, cuh:1575-1585).
- **With it:** the whole kernel has 0 stack, 0 spill bytes and 0 local accesses, at 224 / 56, GS 2, the two-stage
  unroll and 3 slots. `run_w<128>` peaks at R215, and `run_w<80..112>` are clean too.
- Files: `wpath/w16_e.diff` (on the candidate), `wpath/w16_e_x13.diff` (the same line on snap-X13).
- **On snap-X13 by itself** the same line removes no spills (there are none), but the register high-water drops in
  every W loop: `run_wide<128>` R196 -> R124, `run_w<64>` R210 -> R162. The loops lose 2-3 instructions per stage
  (187 -> 184). It is a free hygiene item, bit-identical by construction; I would not ship it alone without a timing.

**Instructions per stage (C):**
- `run_w<128>` with two m-tiles: 318 per 256-row stage = **159 per 128 rows**, against 187 for today's
  `run_wide<128>` (**-15%**).
- The dequant per weight is identical (209 / 105).
- The rest is the per-stage overhead, now paid once per 256 rows.
- The replica's loop is 286: the 32-instruction gap is descriptor / slot arithmetic in vector registers (2 R2UR per
  HGMMA), because the kernel's ring counter is not provably warp-uniform. That is the old b24 leftover, still open and
  separate.

**Shared memory (C):**
- 3 slots fit: 192,704 B; with a 16 KB staging extension 209,088 B.
- 4 slots do not: 243,968 B, unless `postw` leaves `Sched` and the W13 tile is staged in two halves (227,584 B).

**A real bug to avoid (C):** a 16-m-tile W13 unit at 128 tokens stages 32 KB into a 16 KB tile, and the existing assert
(cuh:362-363) does not catch it. Fix it with the extension, NPART 8, or two halves, and tighten the assert to
`>= WMAXN × 256`.

**Expected gain (E):** about **-7% of the expert op** (range -1 .. -13%), -0.25 ms per 16K call on the mean rank. That
is **-3% of a first-turn prefill chunk**, about +1.5% score. Batch 24 said -6..-10%, and the central value holds.

**Order:**
1. M1, the replica sweep plus the clock probe (under 2 minutes of GPU).
2. M2, one ncu pass on X13's route_rows call.
3. Only then the build: the 31-line variant C (`wpath/smem/variantC.diff`, guarded on `ROUTE_ROWS`, the full build's
   SASS unchanged) + the `bq` line + the staging fix + WC80..WC128 re-measured. Then the tree compare and the hashed
   fuzz against snap-X13 (section 3).

## 1. Where the ~220 ns per route goes now (16,384-row call, mean rank, one launch)

**Pass structure (E, `fill_sim.out`):** 68 calls of 16,384 rows from 25 first-turn prompts, layers 1-60, the mean rank.

| Quantity | Today (X13) | Candidate |
|---|---|---|
| Local routes | 16,384 | same |
| W fill | 0.956 | same |
| W routes in passes wider than 64 tokens | 98.9% | same |
| Passes | 142.5 | same |
| Pass widths (all ranks) | 78% at 128, 12% at 112, 4% at 96, 2.4% at 80, 4% at 16-64 | same |
| W units (per 1,000 routes) | 13,409 (818) | **6,840 (417)** |
| L2 -> SM per route | weights 240 KB + token tiles 798 KB = **1,038 KB** | 240 + 401 = **642 KB (-38%)** |

The busiest rank (24.6K routes) looks the same per route.

**In-loop (E, from M stage cycles × the pass mix):**
- Replica stage cycles under the serving ring with DRAM weights: wide 128 = 1,049-1,088, 112 ≈ 960, 96 = 875-920,
  80 ≈ 790; narrow 64 = 1,330-1,383.
- That gives **27,300 SM-cycles per route**, against a tensor floor of 25,690 at this fill.
- At the capped clock (1.38 GHz sustained) that is **~150 ns per route**. Nov 14's ncu put the real loop 8-15% above
  the replica, which gives up to ~165.
- So the stage loop is **150-165 ns of ~209-220 (68-77%)**.

**Outside the loop: 45-70 ns per route (23-32%)**, from the one-launch phase stamps (M, RESEARCH_LOG Nov 15: 16K
calls, 15.6K rows, wall 3,428 us):

| Part | us per call | ns per route | Changed by the candidate? |
|---|---|---|---|
| Outside the kernel: layout kernels (55) + launch latency | 137 | ~8 | no |
| Schedule (`build_order`, entry) | 10.5 | 0.6 | negligible (half the units to cost) |
| Combine | 150-226 | 10-14 | no |
| Consumer phase minus the stage loop | ~485-715 | ~31-46 | **partly, see below** |

The consumer phase is 3,055 us in all, the stage loop 2,340-2,570 of it.

**Inside "consumer phase minus loop".** Nov 14's source-level ncu of a W-heavy launch (M, `rig/stage_b/NONLOOP.md`
section 2) split the comparable time as:
- slot + W13-ack waits 37 us;
- posts to the reducer 35 us;
- W epilogues + staged copy 29 us;
- against 296 us of loop.

That ratio (25% of loop + these) matches the 485-715 us above. What the candidate does to each part (E):

| Part | Mechanism (R) | Effect |
|---|---|---|
| Posts (~35%) | One W-completion post per unit (`post`, cuh:1639). For W13 also the `w13_ack` handshake: the consumer spins until the reducer acks the previous W13 unit (cuh:1634-1637), and the reducer runs `bar.sync 2` + `__threadfence` + `atomicAdd` per W13 unit (cuh:1693-1699). | **halved** |
| Epilogue fixed part | The W13 epilogue waits for every partial buffer back from the reducer (cuh:1512-1516), two `bar.sync 1` (cuh:1519, 1525), the copy-out loop. | **halved** |
| Epilogue per-element work | SwiGLU + bf16 per W13 element; one 2-byte z store per W2 element (`epilogue_w13c` / `epilogue_wc`). | unchanged |
| Slot waits (data not there yet) | Token tiles are 77% of the bytes. | **-38% bytes**, and a longer ring lead (section 4): shorter |
| W13 -> W2 hand-off | `C_CNT1` counts m-tiles (`wmt` added per unit, cuh:1697), and W2 of expert e waits for `NMT1 × P` (cuh:969-970). | Unit-size neutral in logic, but each unit is twice as long (~25 -> ~50 us at the capped clock), so phase tails and the end-of-loop CTA spread (55 us, M) can grow |

**Summed (E, central):**
- Out of the loop: posts -105, epilogue fixed part -28, slot waits -45, tails +25.
- In the loop: ring overhead per stage halved per flop -50; clock from 38% fewer L2 -> SM bytes 0..-100 (taken
  -50); 3-slot ring 0 (the replica decides).
- **Net about -250 us of ~3,450 (-7%).**
- Range: -470 (every term favourable) to -40 (none); **+50..+130 if `run_w<128>` keeps its spills**.

## 2. The exact change

**Shared memory today (C, `wpath/smem/`, offsetof dump), route_rows build:**

| Region | Offset | Bytes |
|---|---|---|
| Ring: 4 slots × 41,984 | 0 | 167,936 |
| Partial sums = W13 staging tile T (`NPART` 4 × 8 warps × 32 × 16 B) | 167,936 | 16,384 |
| mbarriers (24; the 4th per-slot "bfull" barrier is never used) | 184,320 | 192 |
| Desc | 184,512 | 128 |
| `Sched` | 184,640 | 22,464 |
| **Total (spare 25,344)** | | **207,104** |

About `Sched`:
- Its `pairs` / `eid` arrays are sized to 1 in route_rows (cuh:231-232), so batch 24's "~1.5 KB of `Sched` to shed" is
  obsolete for this build. It still applies to the full build (231,904 B).
- `postw` (16,384 B) is most of it, read only by the combine (cuh:1779, 2164-2165).
- `wcnt` / `wpos` (2 KB) are unused in route_rows.

**Layouts with a 51,200-B slot** (C for the 209,088 row, the rest arithmetic):

| Layout | Bytes | Spare | Ring depth |
|---|---|---|---|
| 4 slots, staging 16 KB | 243,968 | −11,520 | 4 |
| 4 slots, `postw` read from global in the combine, W13 tile staged in two halves | 227,584 | 4,864 | 4 |
| **3 slots, staging 16 KB + 16 KB extension** | **209,088** | 23,360 | 3 |
| 3 slots, NPART 8 | 209,152 | 23,296 | 3 |
| 3 slots, W13 tile in two halves | 192,704 | 39,744 | 3 |

The two-halves staging is natural: warpgroup wg produces exactly W2-stage features 64wg..64wg+63. The ring cannot host
the staging tile, because the producer refills released slots during the epilogue.

**Everything keyed to "wide = 8 m-tiles" (R):**

| Where | Today | Candidate |
|---|---|---|
| `wmt(nv)` (cuh:81-83) | `nv > 64 ? WMT_WIDE : WMT` | `WMT` for every nv (route_rows only, if the full build is to stay as is) |
| `wst(nv)` (cuh:85-87), `SLOT` (cuh:99) | `wst(128) + 128 × 256` = 9,216 + 32,768 = 41,984 | 18,432 + 32,768 = **51,200** |
| `NSLOT` (cuh:97) | 4 | **3** |
| `run_w`'s `static_assert WSLOTU` and slot mask (cuh:1354-1355) | power-of-two ring | the slot becomes `(unsigned)n % NSLOT`, as `run_wide` already does (cuh:1475) |
| Consumer switch (cuh:1606-1627) | `run_wide<80/96/112/128>` | `run_w<80/96/112/128>`; `run_wide` and its two tensor maps (`tm1w`, `tm2w`, 8-row box) go |
| Producer (cuh:868-872) | `wide = d.nv > 64` picks the 8-row maps; `expect_tx(wmt(d.nv) × GRAN)` | the 16-row maps always; `expect_tx` follows `wmt` |
| Loader (cuh:984) | B at `slot × SLOT + wst(d.nv)` | unchanged code; follows `wst` |
| `get_item` (cuh:772-776) | U = 512 / wm or 256 / wm units per pass; `d.mt = wm × rb` | unchanged code; follows `wmt` |
| `build_order` (cuh:634) | u0 / u1 = (NMT / wmt) × P; cost `wcost(nv)` per unit | unchanged code; **WC80..WC128 (cuh:152) re-measured for 16-m-tile units**, about 2x (≈ 290 / 324 / 346 / 384 by the stage-cycle ratio). CA / acost / aunit unchanged. Costs only move units between CTAs, not bits |
| Completion counts (cuh:1697, 1701) | `+wmt(d.nv)` m-tiles | Unchanged code. Units × wmt = NMT per pass is invariant, and the W2 gate waits for all W13 m-tiles of all passes of the expert (`NMT1 × nche`, cuh:968-978, 1069). `C_CNT2` is written but never read |
| Dynamic pool when `nW < G` (cuh:669) | | Halved unit counts can move small launches into the pool (speed only) |
| Lending (`muse_spark_expert_lending.py:290, 325`), replicas (`REPLICAS = !ROUTE_ROWS`, cuh:178), Python op (`_MAX_ROUTES_PER_PASS`, tile pad: WMAXN only) | | unaffected |
| `epilogue_w13c` (cuh:1277) | `ks & (NV > 64 ? 3 : 7)`: a wide unit writes half a W2 stage | the mask must follow the unit's m-tile count, not NV (`& 7` for 16-m-tile units) |
| W13 staging (`part`, `NPART × NCW × 32 × 16` = 16,384 B; assert at cuh:363) | a wide unit at 128 tokens stages NV × 128 = 16 KB | a 16-m-tile unit at 128 tokens stages NV × 256 = **32 KB**. Either NPART 8 (+16 KB, 209,088 B in all, fits with 3 slots) or two rounds of 16 KB (acc0's m-tiles = k-step blocks {0,1,4,5}, then acc1's = {2,3,6,7}, each copied out by block). Tighten the assert to `NPART × NCW × 32 × 16 >= wmt(WMAXN) × 8 × WMAXN × 2` |
| W13 copy-out (cuh:1443-1446) | `run_w`'s full-tile copy, `(d.mt / WMT) × NV × 256` | unchanged for NV > 64 (with two rounds: per k-step block) |
| `run_w<NV>` | GS = 2 for NV >= 48 | **register fix** (section 2b) |

**Scope:** guard every change on `ROUTE_ROWS`. The full build's SASS is then byte-identical to X13's (C, 30,613 lines
compared). About 25-30 changed lines in `nvfp4_experts.cuh` (`wpath/smem/variantC.diff`, 31 lines), Python 0, plus
the register work.

**2b. Registers (C, two helpers; `research/b77/wpath/build/`, `wpath/smem/variantC_*`):**

| Build | Local accesses per stage in `run_w<128>` | Kernel spill stores / loads (B) |
|---|---|---|
| snap-X13 (`run_wide<128>`) | 0 | 0 / 0 |
| 16-m-tile, GS 2, 224 / 56 | 45 | 1,032 / 1,576 |
| GS 1, 224 / 56 | 34 | 284 / 820 |
| GS 1, 232 / 40 | 26 | 220 / 648 |
| GS 1, 240 / 24 | 5.5 | 388 / 872 (support warps) |
| GS 1, one stage per loop iteration (no 2-stage unroll), 224 / 56 | 18 spill ops | 188 / 600 |
| GS 1, one stage per iteration, 232 / 40 | 9, plus 13 in the support warps | 152 / 584 |

| **16-m-tile + `bq = {}` (cuh:1574), GS 2, two-stage unroll, 224 / 56** | **0 (R215, 318 instructions)** | **0 / 0, stack 0** |
| `bq = {}` + GS 1 / + per-jj loads / + no unroll | 0 (R201 / R212 / R209) | 0 / 0 |
| `__noinline__` run_w (alone: 2.5 per stage; with bq: 0 in the loop, but 177 elsewhere and +20 instructions per stage) | not recommended | 24 / 24 |

- **Without the `bq` line**, GS 2 at 224 also spilled into the `run_w<64..112>` loops (7-19 per iteration).
- **What spilled:**
  - Once per unit: the consumer's `n`, `na` and `nw13`.
  - Per stage: the ring arithmetic (`n0 + st`, slot, barrier addresses, B-tile base) and a descriptor word.
  - **The undefined `bq` registers** R6-R22 and R152-R155: removing them frees everything.
- **Instructions per stage (C, with the fix):**
  - `run_w<128>` two m-tiles: 318 (dequant 208.5, HGMMA 16 + 4 fences, 5 waits, 6 shared loads) = 159 per 128 rows.
  - `run_wide<128>` today: 187 (184 with the `bq` line).
  - The issue load (~16% of a 2-warp SMSP over a 2,048-cycle stage) is not the bound. The decode stays hidden if the
    replica's MPW 2 MODE 1 / 2 rows confirm it.

**Size (E):** `run_wide` and the wide tensor maps stay, since the full build keeps using them.
- The route_rows-guarded change is about 25-30 lines.
- The register fix is 1 line (`bq = {}`); the staging fix adds ~5.
- Python is unchanged.
- Patch bytes: about +1..+3 KB on X13's 376-377 KB.

## 3. Bit-identity

**Exactly true, by construction (R), as long as the pass cut and the k order stay as they are:**
- **Pass cut:** P and nv come from `build_order` (cuh:610-612) and do not depend on wmt. Every route keeps its pass,
  its column and its token tile.
- **m tiling:** a wgmma m64 tile is four consecutive m-tiles in both layouts.
  - Wide unit: warp w takes m-tile `d.mt + w`. Warpgroup 0 holds `d.mt + 0..3`, warpgroup 1 holds `d.mt + 4..7`.
  - 16-m-tile unit (cuh:1347): warp `4wg + wi` takes `8wg + wi` (acc0) and `8wg + 4 + wi` (acc1). The m64 tiles are
    {0-3}, {4-7}, {8-11}, {12-15} of the unit.
  - Both units start on multiples of their size. So every output row sits at the same row of an m64 tile (16 ×
    (m mod 4) + r) in an `m64nNVk16` with the same NV. **The tile an output row falls into is the same up to which
    warpgroup issues it**: no reliance on wgmma being position-independent is needed.
- **A operand:** produced by the same `dequant(sel4(code word, s), scale2(...))` from the same GRAN bytes.
- **B operand:** the same token-tile column, with the same descriptor stepping `(4jj + s) × (NV / 8) × 256`.
- **k order:** stages 0..31, jj 0..1, s 0..3, the same in `run_w` and `run_wide`. GS changes only how many wgmma share
  a commit group, never the order of a given accumulator's k-steps.
- **Epilogues:** W13 is the same per-element expression (`rb(rb(acc) × gsc)`, SwiGLU, bf16). The staged tile bytes
  are identical:
  - The full-tile offset is `ks × (NV / 8) × 256` with `ks = 4(k >> 6) + (k >> 2 & 3)`.
  - The wide halves write `(mt / 8) × NV × 128 + (ks & 3) × (NV / 8) × 256`, and at NV = 128 that is the same address.
  - So W2 reads the same bytes.
  - W2 (`epilogue_wc`) uses the same rows (`f = 16 mt + g` with the same global mt) and the same expression.
- **Unchanged paths:** the A path and passes of at most 64 tokens.

**History agrees (M):**
- The wide stage was bit-identical to `run_w` when it landed (RESEARCH_LOG Nov 14 14:45: uniform dump 1-16,384 tokens,
  3 recorded windows, single-expert launches of 65-1,024 routes).
- The `-DWMAXN_N=128` `run_w` build was bit-identical to its base (Nov 13).

**What could break bits:** none of the arithmetic. **What could break results:** the hand-off logic
- W2 thresholds counted wrongly would start W2 early or hang;
- the staging overflow found above would overwrite barriers / `Sched`.

**Tests:**
- `rig/tests/experts_tree_compare.py dump` on snap-X13, `check` on the new tree: 29 / 29 cases, every row identical,
  including route_rows 1,025-20,000 rows.
- The hashed sequence fuzz, X13 against the new tree: 20,000 calls, identical hashes, with the replica-table kinds and
  the hang detector.
- compute-sanitizer memcheck and racecheck on two route_rows calls (shared memory map changed).
- The ptxas spill line of all four builds (`SGLANG_JIT_LOG_RESOURCE_USAGE=1 SGLANG_JIT_FORCE_RECOMPILE=1`).

## 4. Three slots instead of four

**Lead and bytes in flight (E, arithmetic):**

| Ring | Lead (stages × cycles) | In flight | Needed per SM | Latency tolerated |
|---|---|---|---|---|
| Today: 4 × 41,984 B | 3 × ~1,070 = **3,200 cycles** | 126 KB | 39 B/clk | ~3,200 cycles |
| Candidate: 3 × 51,200 B | 2 × ~2,100 = **4,200 cycles** | 102 KB | 25 B/clk | ~4,200 cycles |
| 2 slots | 1 × ~2,100 = 2,100 cycles | — | — | — |

The 3-slot ring tolerates more latency than today's (Little's law), so on paper it is not worse. 2 slots is shorter
than today: that matches the measured 2-slot penalty.

**What the measurements say (M):**
- **The 2-slot serving test** (Nov 13, `-DWMAXN_N=128 -DNSLOT_N=2 -DNPART_N=8`) was exactly this geometry at 2 slots:
  x1.123 against the 4-slot N64 base. The 2-slot ring alone at N64 was x1.17. So at equal (bad) ring depth, the
  16-m-tile N128 stage was 4% better than N64.
  - Part of the x1.123 was probably the spill above; the ptxas line was not recorded then.
- **The replica's ring rows:**
  - drain 1-4%;
  - no-drain -2..-4% in the replica, but +16% in the real kernel (Nov 14);
  - the 4-warpgroup 256-row stage (2,160 cycles, 200 KB ring) +5%, register-capped at 96: a different geometry.

  None of them isolates 3 slots at MPW 2: the sweep in section 5 does.
- **"Twice the work per slot" compensates** in the arithmetic: one slot covers 2,048 tensor cycles instead of 1,024,
  and the bytes per tensor cycle drop 38%. **E: neutral to slightly better**; replica to confirm.

## 5. The two measurements (exact commands)

**Gate 0 (no GPU): passed.** With `bq = {}` the candidate is spill-free at 224 / 56 (section 2b).

**M1. Replica sweep plus the clock probe** (`research/b77/wpath/stage/`, the copy of `rig/stage_b/stagerep.py` with
`n % NSLOT` for 3 slots; 13 modules pre-built on the CPU). **Under 2 minutes of GPU:**
```
cd /home/ubuntu/okc-work/serving/research/b77/wpath/stage
CFGS=$(grep -v '^#' configs_c.txt | tr '\n' ' ')
flock /home/ubuntu/okc-work/.gpu.lock docker exec okc-serve bash -lc \
  "cd /work/serving/research/b77/wpath/stage && python stagerep3.py --reps 7 --nst 512 --tag c1 --out results_c.jsonl $CFGS" | tee sweep_c.log
flock /home/ubuntu/okc-work/.gpu.lock docker exec okc-serve bash -lc \
  "cd /work/serving/research/b77/wpath/stage && python clockprobe3.py NV=128,MPW=1,NSLOT=4,PIPE=1,DRAMW=1 NV=128,MPW=2,NSLOT=3,PIPE=1,DRAMW=1 NV=128,MPW=2,NSLOT=4,PIPE=1,DRAMW=1 NV=128,MPW=2,NSLOT=2,PIPE=1,DRAMW=1" | tee clockprobe_c.log
```

**Reading:**
- ns per route = ns/stage × 24 / 132 for MPW 1, × 12 / 132 for MPW 2 (NV 128).
- Cycles are compared per 1,024 tensor cycles: the MPW 2 stage is 2,048.
- The first row must reproduce Nov 14: 1,087 cycles, 790 ns sustained.

**GO:**
- MPW 2 / 3 slots, sustained ns per route ≤ 1.00 × MPW 1 / 4 slots.
- MODE 1 / MODE 2 rows confirm the decode is still hidden (full ≈ wgmma-only).
- The clock probe gives the clock effect of the 38% fewer bytes directly.

**NO-GO:** at least 2% worse per route.

**M2. One ncu pass on X13's route_rows build, one 16K call** (with `-lineinfo`; the bench takes the GPU lock itself,
so no flock):
```
docker exec okc-serve bash -lc 'cd /tmp && PYTHONPATH=/work/serving/snap-X13/python ncu --kernel-name regex:moe_kernel \
  --launch-skip 1 --launch-count 1 --cache-control none --clock-control none --import-source yes \
  --section SpeedOfLight --section MemoryWorkloadAnalysis --section WarpStateStats --section SourceCounters --section LaunchStats \
  --metrics dram__bytes_read.sum,l1tex__m_xbar2l1tex_read_bytes.sum,l1tex__m_xbar2l1tex_read_bytes_mem_global_op_tma_ld.sum,sm__pipe_tensor_op_hmma_type_hmma_hgmma_qgmma_cycles_active.avg.pct_of_peak_sustained_active,smsp__issue_active.avg.pct_of_peak_sustained_active \
  -o /work/serving/research/b77/wpath/ncu_x13_16k -f \
  python /work/serving/rig/bench/launch_size_bench.py --maxm 20480 --windows 1 --cflag=-lineinfo'
docker exec okc-serve ncu -i /work/serving/research/b77/wpath/ncu_x13_16k.ncu-rep --page source --csv --print-source cuda,sass \
  > /home/ubuntu/okc-work/serving/research/b77/wpath/ncu_x13_16k_src.csv
```
- Launch 1 is rank 0's first timed 16K call of window 0. The JIT rebuild for `-lineinfo` is a CPU minute or two
  before the kernel runs; the kernel under ncu is a few seconds.

**Attribution:** `python3 research/b77/wpath/ncu_regions_x13.py research/b77/wpath/ncu_x13_16k_src.csv
<kernel duration us>`. It is the Nov 14 `nonloop_regions.py` with X13's line map; leaf helpers are charged to their
caller by address.

**Consumer-warp samples are split by X13 source region:**
- the stage loop (cuh:1352-1430, 1474-1509);
- slot waits;
- the `w13_ack` spin (1634);
- `post` (1532-);
- the epilogues (1265-1321, 1431-1451, 1510-1528);
- the reducer's fence (1693-1699).

**Read off:**
- `dram__bytes_read` against 142.5 passes × 28.3 MB = 4.0 GB (no L2 sharing) or about 0.9 GB (one stream per expert).
  This shows whether co-scheduling an expert's passes is a separate lever.

**GO:** per-unit regions (posts + epilogue fixed parts + unit-start waits) plus slot waits ≥ ~8% of consumer-warp
time.

**Not needed:** the pass-width sweep of the 256-token idea. It is closed (batch 24, your 12:05 entry).
