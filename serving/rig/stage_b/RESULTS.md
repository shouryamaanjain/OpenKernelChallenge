# Geometry B stage measurements (H100 SXM, 2026-11-14)

Legend: **M** = measured here; **E** = estimate or arithmetic from measured numbers. Files: `stagerep.py` (replica),
`results.jsonl` (every timing), `sweep_*.log`, `clockprobe.log`, `ptxas_all.jsonl`, `ncu_prefill.ncu-rep`,
`ncu_raw.csv`, `ncu_source_l{0,3,8}.csv`, `ncu_regions.py`, `sasscmp.py`, `sass/`.

## 0. Corrections to the brief

1. **The existing replica (`muse_moe_w4a16/bench/wgsrep.py`) does not replicate `run_w`.** It models the
   kernel-track external WGS kernel:
   - 4 consumer warpgroups and 1 m-tile per warp;
   - a 36 KB stage of 256 rows x 256 K, which is two serving stages of FLOPs at equal N;
   - the DQ7/KPERM3 decode, which builds a scale per word (~13.8 instructions per word);
   - its own x ring.

   I wrote `stagerep.py` from `run_w`'s own code instead: `dequant` / `scale2` / `sel4` / `bdesc` verbatim, the
   GRAN layout, RS `wgmma m64nNVk16`, GS = 2 commit groups, `wg_wait<1>` and the `wg_wait<0>` drain, and the
   serving ring protocol (producer TMA, descriptor barrier, loader TMA into the same slot, full count 2, empty count =
   consumer warps).
   - The old replica still reproduces its recorded numbers on this box (M: N64 2377, wgmma-only 2049, N16 1629
     cycles, against 2377 / 2049 / 1625 in KT/RESEARCH.md).
   - **Its conclusion "decode + RS wgmma = their sum" does not hold for `run_w`'s loop.** The control overlaps
     partly (1323 cycles against 608 + 1025), and geometry B hides the decode completely.
2. **"~1.06 us per stage" is not the stage loop.**
   - The real kernel spends ~2130 cycles per N64 stage overall (E, from ncu: launch 3 = 32 full N64 passes,
     510 us at 1.558 GHz, 372 stages per CTA).
   - Only ~1500-1525 of those cycles are inside the W loop. That is 70-72% of consumer-warp time (E, from ncu
     sample shares), and 8-15% above the replica's ring control (1330-1383 cycles, M).
   - The remaining 28-40% of consumer time is outside the stage loop: prologue, packing, epilogues, A units,
     combine, and waits. Geometry B does not touch that time.
3. **The "~20 issue cycles per RS wgmma" figure (cuh:1739) is not a limit at N >= 64.**
   - wgmma alone runs at exactly the tensor floor (1025 cycles for 1024).
   - With geometry B the full stage runs at that floor too.
4. **Clock.** The ALU-only `clkcal` kernel gives 1.830 GHz (M). Under sustained tensor or HBM load the GPU sits at
   its 700 W power cap (throttle reason 0x4) and the SM clock drops (M, `clockprobe.log`):

   | Load | SM clock |
   |---|---|
   | wgmma only | 1.75 GHz |
   | Full B, static data | 1.68 GHz |
   | Full control, static data | 1.79 GHz |
   | Ring with L2-resident weights | 1.48-1.50 GHz |
   | Ring with DRAM-streamed weights | 1.32-1.41 GHz |

   - Cycles are therefore the clean comparison.
   - The ns columns below come from globaltimer over 7 short launches per run (burst), with sustained figures
     (3 s back to back) given where measured.
   - ncu ran at its locked base clock (~1.55 GHz).

## 1. Table (all M unless marked; 132 CTAs x 1 per SM, 512 stages per launch)

- Spread: cycles are the median of 14 launches over two separate sweeps (7 for rows marked 7); min-max is under 1.5%
  except where shown.
- **ns/route** = ns per stage x (stages per route) / 132. Stages per route are 24 at N64 or N128, 32 at N96 and
  27.4 at N112 (E, arithmetic). The NWG = 3 / 4 rows are normalised per 128 x 128 x 128 stage-equivalent.
- **regs** = consumer registers per thread: the highest register index + 1 in SASS. ptxas `-v` reports the launch cap
  (168 at 384 threads; setmaxnreg raises consumers to 224 as in serving). No configuration spills (0 B spill and
  0 B stack in every build).

### Shared-memory-resident data (no ring)

| Configuration | cycles full / decode only / wgmma only | ns/stage full (burst; sustained) | ns/route (burst; sustained) | regs | Notes |
|---|---|---|---|---|---|
| **Control**: 2 m-tiles/warp, 2 WGs, N64, GS 2, drain | 1323 [1307-1339] / 608 / 1025 | 736; **795** | 134; 145 | 141 | 1.29x the tensor floor; 300 cycles of decode exposed |
| Control, no drain | 1279 | 719 | 131 | 156 | -3.3% |
| Control, ordered WG issue (ping-pong) | 1521 | 841 | 153 | 146 | +15%, worse |
| **B: 1 m-tile/warp, 2 WGs, N128, GS 2, drain** | **1025.8** / 320 / 1025 | **579; 622** | **105; 113** | 112 | at the tensor floor; decode fully hidden |
| B N112 | 925 / - / 897 | 522 | 109 | 104 | 3% over its floor |
| B N96 | 846 / 321 / 769 | 478 | 116 | 96 | 10% over its floor, and more stages per route |
| B N128 GS 4 / GS 1 | 1033 / 1080 | 581 / 604 | 106 / 110 | 123 / 100 | GS 2 is best |
| B no drain | 1025.1 | 578 | 105 | 120 | already at the floor |
| B ordered WG issue (named barriers) | 1285 | 714 | 130 | 113 | +25%, worse |
| B WG1 start offset of 500 cycles | 1025.0 | 579 | 105 | 112 | neutral |
| B 3 WGs (192-row stage) | 1537.5 / 458 / 1537 = 1025 per eq | 577 per eq | 105 | 112 (cap 152) | floor; smem ring 182 KB |
| B 4 WGs (256-row stage) | 2158 / 592 / 2049 = 1079 per eq | 596 per eq | 108 | 96 (= cap) | +5%; register-capped |

### Ring protocol (producer + loader TMA, full/empty barriers), token tiles L2-resident

| Configuration | cycles full / decode only / wgmma only | ns/stage full (burst; sustained) | ns/route (burst; sustained) | regs | Notes |
|---|---|---|---|---|---|
| Control, weights from DRAM | 1383 / 1408 / 1354 | 834; **982** | 152; 179 | 141 | burst: decode-only = wgmma-only = 776 ns, i.e. HBM-bound (132 x 18 KB / 776 ns = 3.1 TB/s) |
| Control, DRAM, no drain | 1348 | 824; 1008 | 150; 183 | 157 | -2.5% cycles |
| Control, DRAM, ordered issue | 1578 | 911 | 166 | 149 | worse |
| Control, weights L2-resident | 1330 | 748; 889 | 136; 162 | 141 | |
| Control, L2, no drain | 1319 (7) | 743 | 135 | - | -0.8% |
| **B N128, weights from DRAM** | **1088** / 1172 / 1043 | **672; 790** | **122; 144** | 114 | 6% over the floor; HBM 1.8 TB/s; L2 -> SM 8.2 TB/s burst |
| **B N128, DRAM, no drain** | **1049** | 660; 776 | 120; 141 | 120 | -3.6% cycles, -1.8% ns |
| B N128, DRAM, ordered issue | 1348 | 775 | 141 | 115 | worse |
| B N128, weights L2-resident | 1058 | 617; 714 | 112; 130 | 114 | |
| B N128, L2, no drain | 1046 (7) | 614 | 112 | - | |
| B N96, DRAM | 920 / - / 802 | 568; 667 | 138; 162 | 98 | worse per route than N128 |
| B N96, DRAM, no drain | 875 (7) | 548 | 133 | - | |
| B 3 WGs, DRAM | 1557 = **1038 per eq** | 642 per eq; 761 per eq | 117; 138 | 112 | -4.6% cycles vs 2 WGs; 192-row stage does not divide 8192 / 4096 rows |
| B 3 WGs, DRAM, no drain | 1556 (7) | 641 per eq | 117 | - | the drain does not matter here |
| B 3 WGs, L2 | 1541 = 1027 per eq (7) | 588 per eq | 107 | - | |
| B 4 WGs, DRAM | 2160 = 1080 per eq / - / 2068 | 654 per eq; 767 per eq | 119; 139 | 96 | ring 200 KB: no room for serving's ~36 KB of other smem with 4 slots |
| B 4 WGs, L2 | 2130 = 1065 per eq | 605 per eq | 110 | 96 | |

Caveats:
- Decode-only (MODE 1) keeps each word alive with one predicated-off 16-B `st.shared` (an empty asm sink was
  removed by ptxas). Without HGMMAs in the loop, ptxas also moves half the bf16 multiplies to `HFMA2.MMA`, so MODE 1
  slightly understates the decode cost.
- MODE 3 (decode plus wgmma on independent operands) is slower than full (control 1479, B 1174) because of the sink
  stores. It is not informative and is left out of the table.
- Remaining replica differences from `run_w`:
  - weights move as a 1-D contiguous bulk copy, not the 3-D tensor-map box of 16 strided granules;
  - there are no unit boundaries (no epilogue or accumulator reset every 32 stages);
  - the loader does not poll readiness counters;
  - there is no reducer or helper traffic;
  - the descriptor sits in uniform registers (see section 3).

## 2. ncu on the real kernel (wt-next "full" build, `experts_prefill.py --busiest --windows 1`, M)

- ncu attached inside okc-serve without issues: `ncu_run.sh`, `--set full` plus extra metrics, the 16 launches of
  the first call, 1024 tokens each.
- The SM clock was locked at ~1.55 GHz (ncu default), so absolute TB/s are at that clock.
- Representative launch 3: 32 full N64 passes, 510 us. The range over launches 0-11 (all with W work) is in brackets.
  Launches 13-15 hold only tokens with no local expert: 34-38 us, no tensor work.

| Metric | Launch 3 | Launches 0-11 |
|---|---|---|
| Tensor pipe active (HGMMA, % of peak over active cycles) | **49.0%** | 43.8-49.0 |
| Issue slots used (`smsp__issue_active`) | **38.4%** | 37.3-41.8; 0.41 issued per scheduler-cycle; 3 warps per scheduler, 0.61 eligible |
| L2 -> SM read (`l1tex__m_xbar2l1tex_read_bytes`) | **3.51 TB/s**, of which TMA loads 3.36 | 3.40-3.65 |
| L2 traffic (`lts__t_bytes`) | 4.17 TB/s = 45% of L2 peak | 4.05-4.70 TB/s |
| DRAM read | **0.67 TB/s = 23% of peak** | 0.66-1.35 TB/s, 21-43% |
| Pipes | ALU 36%, FMA 20% | |

Stall reasons per issued instruction:

| Scope | Top reasons |
|---|---|
| All 12 warps, launch 3 | long_scoreboard 22%, wait 13%, selected 13%, barrier 11%, dispatch 9%, math_pipe_throttle 6%, not_selected 6%, sleeping 6%, short_scoreboard 4% |
| Inside the N64 W loop (48% of all samples, ~72% of consumer-warp time) | selected 21%, wait 17%, dispatch 16%, math_pipe_throttle 11%, barrier 10%, not_selected 9%, long_scoreboard 2% |

- long_scoreboard and sleeping belong almost entirely to code outside the W loop: support-warp polls,
  NANOSLEEP, EXIT, and the A path.
- Inside the N64 loop, samples by instruction class:

| Class | Share | Main stalls |
|---|---|---|
| Integer ALU (LOP3/SHF/PRMT) | **42%** | wait, math throttle, dispatch |
| HMUL2 | 14% | |
| IMAD/VIADD | 13% | |
| `WARPGROUP.DEPBAR` (the wgmma wait) | 12% | all of the loop's "barrier" stall |
| **R2UR** | **6.4%** | |
| HGMMA | 5% | |

- Reading: no unit is saturated (tensor 49%, issue 38%, L2 45%, DRAM 23%). The loop is latency-bound on the
  half-rate integer decode chain plus the wgmma wait, and the L2 -> SM bandwidth is not the wall today.

## 3. Verdict

**Does geometry B reach the estimate?** Yes, and it goes further, for the stage loop itself.
- In `run_w`'s own code B runs at the tensor floor: 1025.8 cycles against 1024, M.
- The decode (320 cycles) is completely hidden, against 300 cycles exposed in today's control.
- With the serving ring protocol B costs 1049-1088 cycles (DRAM-streamed weights) or 1046-1058 (L2-resident),
  against 1319-1383 for the control: **-20 to -24% cycles per stage**.
- At the 700 W power cap the wall-clock gain is ~20% (622 vs 795 ns static, 776-790 vs 982 ns with DRAM).
- The E14-4 model predicted 0.8 / 1.06 = -25%.

**What bounds B.** B is bound by the tensor pipe plus ~2-6% of ring/TMA overhead.
- HBM is not a bound: B halves the weight bytes per FLOP, so it needs 1.8 TB/s.
- The extra token-tile traffic (8.2 TB/s L2 -> SM in burst, 7.0 TB/s sustained, M) did not throttle this replica.
- Below that, the clock is set by the power cap, not by any pipe.

**Variants:**

| Variant | Result |
|---|---|
| No drain | -2 to -4% under the ring, 0 in static |
| Ping-pong of the warpgroups | **harmful** (+14 to +25%); a plain start offset is neutral |
| 3 WGs | a further -4.6% under DRAM streaming, but a 192-row stage does not divide the 8192 / 4096 rows |
| 4 WGs | register-capped at 96 and +5% |
| N96 / N112 | worse per route than N128 |

**Expected end-to-end effect (E).**
- In the real kernel the W loop is only ~70% of consumer time, and the in-loop stage already costs 8-15% more than
  the replica.
- So B at full passes is worth ~213 -> ~180 ns/route (-15%), not -27%, unless the ~600 cycles per stage of
  outside-loop time (≈70 ns/route) also shrink.

**Waste in today's serving loop that the replica shows.**
1. The wgmma B descriptor is rebuilt in vector registers and moved with **2 `R2UR` per HGMMA plus an `IMAD.MOV` of
   the constant high word** (SASS of the 11-14 12:10 full build, also N48/N32).
   - That is 32 R2UR + 16 IMAD.MOV per stage per warp: 319 instructions per stage against 274.5 in the replica,
     whose descriptor stays in uniform registers (+16%).
   - R2UR carries 6.4% of the loop's stall samples.
   - A per-thread shared-memory load of the stage index did not reproduce it in the replica, so the cause in the
     big kernel (uniform-register pressure, or how `n0` arrives) is unconfirmed. The likely fix is to make the
     descriptor base warp-uniform, for example `__shfl_sync(..., 0)` on `n0` or the slot, and check the SASS.
2. The stage-end drain costs 1-4%. The block comment at cuh:1688-1689 ("no drain at stage boundaries") is stale.
3. The ordered-warpgroup idea (E14-4 C) should be dropped; it measured +14 to +25%.
