# w16: route-row builds run 65-128-token passes as 16-m-tile units (run_w), 3 ring slots

**Labels:** C = compiled here (the JIT's flags, `tools/cc.sh`), R = read, M = measured (M1, `../wpath/stage/`), E = estimate.

## 1. The change

**Files:**
- `w16.diff` (9,792 B, sha256 dce3d6519097b89a): against snap-X13, one file
  (`python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts.cuh`, 2,231 -> 2,267 lines).
- `patch-X13w16.diff` (379,842 B, sha256 44ae23074a121a57): patch-X13 with that file replaced. **+2,508 B**, 20,158 B
  under the cap. `git apply --check` passes on `rig/upstream/base-wt`.
- **Python untouched (R):** the op mirrors only WMAXN (tile padding, `_MAX_ROUTES_PER_PASS`). The launcher takes
  `SMEM_BYTES` from the header, and its two 8-row-box tensor maps are still encoded, just unused in route rows.
- Regenerate with `python3 tools/make_w16.py src_x13/nvfp4_experts.cuh src_w16/nvfp4_experts.cuh`: 16 exact-string
  edits, each must match once.

**What it does. Every item is guarded by `ROUTE_ROWS`, so the other three builds compile to the same SASS:**

1. `wmt(nv)` returns 16 for every nv in route rows. `wst`, `SLOT` (51,200 B), the unit counts per pass, `d.mt`, the
   loader's B offset and the completion counts follow automatically.
2. `NSLOT = ROUTE_ROWS ? 3 : 4`. `run_w`'s slot is `(unsigned)n % NSLOT`, a mask at 4, so the full build is
   unchanged. The power-of-two assert goes; every other ring index was already `% NSLOT`.
3. **The consumer dispatch** sends 80 / 96 / 112 / 128 to `run_w<NV>` (`if constexpr (ROUTE_ROWS)`). The producer's
   8-row maps are selected by `wmt(d.nv) == WMT_WIDE` instead of `d.nv > 64`.
4. **The W13 epilogue's half-stage mask** follows the unit's m-tile count (`wmt(NV) == WMT_WIDE ? 3 : 7`), not NV.
5. **W13 staging: the tile extends past the partial sums** (`PART_BYTES = max(partial sums, W13T)`; route rows 32 KB,
   other builds unchanged at 16 KB). The barriers, Desc and Sched move up 16 KB.
   - **I took this over NPART 8 and over two halves because it is layout only.** The reducer never touches bytes
     past its NPART buffers. The epilogue's existing wait (every partial buffer back) still covers the overlapping
     first 16 KB, and the existing `bar.sync 1` after the copy-out covers reuse.
   - NPART 8 would change the A path's partial pipeline (barrier count, buffer cycling, reducer timing).
   - Two halves would add new epilogue and copy-out code.
6. **Asserts that would have caught the overflow:**
   - `w13_stage_bytes(nv) = wmt(nv) × 8 × nv × 2`, asserted for 64 and WMAXN at the layout;
   - at the point of use, `static_assert(NV * 256 <= PART_BYTES)` in `run_w` and `NV * 128 <= PART_BYTES` in `run_wide`.

   In route rows, today's 16 KB tile fails the `run_w<128>` one.
7. **`bq` defined in route rows:** the A path's `uint4 bq[8][2]` is zero-filled at the start of each A run, inside
   `if constexpr (ROUTE_ROWS)`.
   - Left undefined, ptxas keeps its registers live through the W loops, and the 16-m-tile 128-token loop spills
     (45 local accesses per stage).
   - It is behaviour-neutral: `load_b` fills `bq` before first use, because `key_prev = -1`.
   - I guarded it so rows8 / rows32 / full keep X13's SASS byte for byte. The unguarded `= {}` is the hygiene version
     for all builds (`../wpath/w16_e_x13.diff`).
8. **WC80 / 96 / 112 / 128 = 266 / 288 / 331 / 370 in route rows** (145 / 162 / 173 / 192 elsewhere).
   - Rule: WC64 × stage cycles / 1383, the same rule the wide values used, with M1's 16-m-tile cycles (3 slots, DRAM):
     1,634 at 96, 1,875 at 112, 2,098 at 128. 80 is the midpoint of 64 (1,383) and 96.
   - **Sensitivity:** on Nov 14 scaling the whole table by ×0.9 / ×1.1 / ×1.2 moved the busiest rank ±0.5%
     (RESEARCH_LOG 14:45). Units are now twice as long, so tail balance is coarser. If the A/B is borderline, a
     ×0.85 / ×1.15 pair settles it. Costs move units between CTAs only, never bits.

## 2. Compile evidence (C; `tools/build_all.sh`, outputs in `build/`)

| Build | x13 regs / stack / spill st / spill ld | w16 regs / stack / spill st / spill ld | Shared memory x13 → w16 | SASS |
|---|---|---|---|---|
| rows8 | 168 / 0 / 0 / 0 | 168 / 0 / 0 / 0 | 211,424 → 211,424 | **byte-identical** (10,249 lines; names normalized) |
| rows32 | 168 / 0 / 0 / 0 | 168 / 0 / 0 / 0 | 211,552 → 211,552 | **byte-identical** (10,073) |
| full | 168 / 0 / 0 / 0 | 168 / 0 / 0 / 0 | 231,904 → 231,904 | **byte-identical** (30,617) |
| route_rows | 168 / 0 / 0 / 0 | 168 / 0 / 0 / 0, **0 LDL / STL** | 207,104 → **209,088** (NSLOT 3, SLOT 51,200, PART_OFF 153,600, BAR_OFF 186,368, Sched 22,464 at 186,624) | changed by design. The five layout kernels are identical; `moe_kernel` goes 13,728 → 16,688 instructions |

**The route_rows stage loops (C, `../wpath/tools/evalbuild.py` on the nvdisasm listing):**

| Loop | x13 | w16 |
|---|---|---|
| 64x128 | `run_wide`, 187 per 128-row stage, R196 | `run_w`, **318 per 256-row stage (159 per 128 rows), R215** |
| 64x112 / 64x96 / 64x80 | 186 per 128 rows | 314.5 per 256 rows |
| 64x64 | 319 | 314.5 |
| 64x48 | 315.5 | 314.5 |
| 64x32 | 311.5 | 310.5 |

LDL / STL is 0 in every loop. setmaxnreg stays 224 / 56.

**Hygiene:**
- clang-format 20.1.7 (`--style=file`, `kernels/jit/.clang-format`): 0 changes.
- codespell 2.4.1: clean on the file and the added lines.
- ASCII only.

## 3. The 4-slot variant: not delivered

It needs two non-trivial changes:
- `postw` out of `Sched` (16 KB): the combine reads `p.postw` from global for every route. That is the combine already
  shown to be latency-chain bound, at 150-226 us per 16K call.
- The W13 tile in two halves: new epilogue and copy-out code.

M1 in cycles puts 4 slots at -1.4% against 3 (2,068.8 vs 2,098.4). The ~5% in the clock probe is mostly its ±3% clock
spread between runs (1.394 vs 1.346 GHz). I do not rate it small or safe enough for now. If the 3-slot A/B lands, it is
a separate item with its own combine timing.

## 4. On the GPU, in order

`B=<container path of the tree with w16.diff>`.

1. **`bash research/b77/w16/gpu_tests.sh`** (~15 min; stops at the first failure; logs in `w16/logs/`):
   0. JIT build with `SGLANG_JIT_LOG_RESOURCE_USAGE=1 SGLANG_JIT_FORCE_RECOMPILE=1`: every ptxas line 0 spill / stack.
   1. `experts_tree_compare.py` dump with snap-X13, check with B. Must be **29 cases, 0 failed, largest row error
      0.0e+00**. Launch sizes are unchanged, so no path-change exemptions apply.
   2. `experts_sequence_fuzz.py --calls 20000 --seed 5`: hash-out with X13, hash-check with B. Must be **20,000
      outputs bit-identical**, covering the borrowed (lending) and masked kinds.
   3. `compute-sanitizer --tool memcheck` on `experts_sanitize_cases.py`. It covers every pass geometry and 20,480-row
      route-row launches filled to the last row (the shared-memory map changed). Must show 0 invalid / out-of-bounds
      lines. ERROR SUMMARY 20 is the known cuGetProcAddress noise.
2. **`bash research/b77/w16/ab_w16.sh`** (~10 min):
   - three interleaved rounds A B A B A B of `rig/bench/launch_size_bench.py --maxm 20480` (8 windows × 8 ranks,
     16,384 and 8,192 tokens, best of 5);
   - A-vs-A and B-vs-B drift lines;
   - output checksums A vs B, which must match because the inputs are seeded.

   **A real -2%** shows as all three rounds ≤ ~x0.985 with drift inside ±1%. Expectation (E): -2..-7% in the loop
   (M1), plus the halved per-unit costs; wpath.md's central estimate is -7% of the op.
3. **Optional, if 1-2 pass:** lending bench (`rig/bench/lending_bench.py`), since borrowed calls use the same build.
   Then the schedule-cost pair (WC ×0.85 / ×1.15) if the A/B is borderline.
