# Where the time outside the W stage loop goes (H100, 2026-11-14)

Legend: **M** = measured; **E** = estimate. Kernel: wt-next `nvfp4_experts.cuh` ("full" build, MAXM 1024).

Files:
- `nonloop_timing.py` + `nonloop_timing.log` / `nonloop_timing_real.log`: direct timing without ncu.
- `other_kernels.py` + `.log`: the op's non-kernel GPU work.
- `ncu_run_lineinfo.sh`, `ncu_lineinfo.ncu-rep`: the same build plus `-lineinfo` (SASS unchanged), no cache flush,
  unlocked clock.
- `nonloop_regions.py` + `ncu_li_src_l{3,12,13,14}.csv`: per-region sample attribution.
- `experts_prefill_sb.py`: a copy of the bench with its `--variants` tuple/list bug fixed.

## 1. Direct timing (no ncu; normal clock; 20 reps; median; M)

| Case | moe_kernel us per launch | Note |
|---|---|---|
| T=64, no local route | 12.6 | the floor: launch, init, exit, and the helper's 8 us timer (section 2) |
| T=256, no local route | 14.9 | |
| **T=1024, no local route** | **25.9** | +13.3 us over T=64: the per-token id scan (about 14 ns per token) |
| T=1024, 1 local route in total | 33.7 | +7.8: one A-path expert streams its 28 MB of weights |
| T=1024, 64 routes of expert 0 (1 full pass) | 84.8 | +59: a lone pass is a latency chain (W13 unit, then W2 unit, 32 stages each, on 32 + 16 CTAs) |
| T=64, 64 routes of expert 0 | 70.2 | the same +58 |
| T=1024, 1 route each over 32 experts (32 N32 passes) | 391.7 | |
| T=1024, 8 local routes each (128 full passes) | 1770.7 | 216 ns per route |
| T=2048, no local route | 27.0 per launch (2 launches) | **plus 100.6 us of grouping kernels** |
| **T=16384, real routing** (busiest rank, the `experts_prefill` window, 22,310 routes) | per launch: 717 702 460 458 548 459 544 315 398 345 323 361 209 **33 29 30**; sum **5931** | **other kernels 441 us**; op wall time 6506 us |
| T=16384, no local route | 16 x 26-29, sum 457 | other kernels 422 us; wall 1140 us |

**The fixed part of one 16,384-token call is about 850 us, about 13% of the 6.5 ms call (E, from the M rows).** It has
two pieces of similar size:
- (a) about 26 us per launch x 16 of in-kernel setup, tail and exit (the no-local-route call measures 457 us);
- (b) **432 us of the op's own torch kernels** around the 16 launches (M, `other_kernels.log`):

| Torch kernel | us per call |
|---|---|
| `index_copy_` scatter of the output (2-byte elementwise kernel, ~1.2 TB/s) | 220 |
| `index_select` gathers of x / ids / weights | 118 |
| argsort of the 64-bit mask keys (radix sort) | 53 |
| memset | 16 |
| small ops | ~25 |

Launches 13-15 hold no local route and cost 92 us per call (M).

## 2. Inside a launch: regions by source function (ncu, -lineinfo, unlocked clock; E)

Method:
- Samples are attributed by source line. Leaf helpers (`mbar_wait`, `match_any`, `nanosleep`) are charged to the
  nearest caller code by address.
- Per-warp us are normalised by the consumer warps, which stay resident the whole launch:
  rate = consumer samples / (8 x duration).
- Wall time is set by the slowest warp, so the critical path is stated explicitly.
- ncu durations run about 20-35% above direct ones (35.7 / 31.8 us against 26-29 us direct for empty launches).

### Empty launch (13; 35.7 us under ncu, ~29 us direct). Per-warp timeline

| Order | Region (lines) | Warps | us under ncu |
|---|---|---|---|
| 1 | entry: id loads, mbarrier init, Sched init (2155-2240) | all | 0.7 |
| 2 | **routing ids -> smem: serial global loads** (2249-2253) | all | **6.3** |
| 3 | ctrl clear + expert counts with `match_any` (2260-2267) | all | 3.5 |
| 4 | constants cp.async + x `prefetch_l2` (2269-2303) | 1-11 | 0.8 |
| 5 | **`build_pairs7`: per-expert pair lists** (1001-1044) | consumers 1-7; warp 0 runs `build_order` 3.2 meanwhile | **9.6** |
| 6 | dispatch barrier, setmaxnreg, cp.async wait (2309-2330) | all | 2.9 |
| 7 | consumer: slot wait for the stop descriptor, post (1873, 1936-1938) | consumers | 1.8 |
| 8 | combine: ~8 tokens per CTA, zero rows (2009-2096) | consumers | 5.3 |
| 9 | exit barrier, **waiting for the helper** (2334) | consumers | 5.6 |
| — | **helper: 8 us `CLR_DELAY_NS` timer, then sentinel restore and prevr scan** (1340-1415) | helper warp 11 | **14.7, from step 6 to the end: the critical path** |
| — | producer / loader / reducer | 8 / 10 / 9 | 2.6 / 4.6 / 3.7, then exit |

- **Critical path (E): ~22 us of setup (steps 1-6) -> helper ~14.7 us -> exit.**
- The consumers finish about 6 us before the helper does. Launch 14, which follows an empty launch and so has
  nothing to restore, shows the same pattern (helper 16 us).
- This matches the direct numbers: T=64 costs 12.6 us (setup ~3-4 + helper timer 8 + scan), and every 1024 tokens
  add ~13 us of steps 2-5.

### W-heavy launch (3: 32 full N64 passes; 460 us under ncu). Consumer-warp timeline

| Region (lines) | us per consumer warp | Note |
|---|---|---|
| `run_w` stage loop (1696-1801) | 296 (64%) | |
| consumer loop outside `run_w`: slot waits, W13 ack wait (1873, 1899, 1928-1931) | 37 | waiting for weight/token TMA and for the W13 -> W2 hand-off |
| `post` -> reducer (1848) | 35 | waits for a free partial buffer; the reducer frees one after its per-W13-unit `__threadfence(); atomicAdd` (1990-1995) |
| combine (2009-2096) | 31 | mostly waiting on other CTAs' z rows (sentinel poll, 2034): the end-of-launch tail |
| W epilogues + staged tile copy (1635-1683, 1802-1823) | 24 + 5 | |
| exit barrier | 14 | |
| setup: ids 4.9, counts 3.1, `build_pairs7` 7.3, `build_order` 4.0 (warp 0), dispatch 3.0, other 1.5 | ~20 | |

- Support warps: producer 259 us (62% of its samples sleeping in `mbar_wait_s`); loader 289; helper 251, of which
  prepack_x 31; reducer 49.
- None of them is the tail in a W-heavy launch.

### Questions asked directly
- **Every CTA builds identical route lists from the ids: yes.** cuh:961 says so. The id copy, the counts and
  `build_pairs7` scan all 8 x T ids in every CTA, three passes with `match_any`. This is ~20 us of the ~22 us setup
  under ncu, and nothing else starts before it: the producer starts after the barrier at cuh:2309.
- **A polling exit: no.** The exit is one `__syncthreads` plus `red.add` (cuh:2334-2337). Its wait is the slowest
  warp: the helper in short launches, the combine tail in long ones.
- **A full-scratch reset: no.**
  - The helper restores only the previous launch's local rows (16 KB per local pair, one pair per 200 ns poll).
  - `ctrl` clears 128 ints in one CTA (cuh:2260).
  - The **8 us start delay** of that restore (cuh:1350, `CLR_DELAY_NS` = 8000 at cuh:127-130) is what holds short
    launches open.

## 3. Fixes, ranked by saving per 16-launch call (E unless noted; all keep bits identical)

| # | What | Lines | Saving per call | Effort |
|---|---|---|---|---|
| 1a | Replace `torch.empty_like(out).index_copy_(0, order, out)` with a gather by the inverse permutation (`inv = torch.empty_like(order); inv[order] = arange(T)`, then `out.index_select(0, inv)`); this uses the 16-byte vectorized gather (118 us for the same bytes) instead of the 2-byte `index_copy` kernel (220 us). Pure data movement. | py:296 | **~100 us (1.5%)** | trivial, Python only |
| 1b | Drop the gathers and the scatter: pass `order` (int32 [T]) to the kernel and index through it. Per launch, x rows become `x + order[t0 + t] * HD` and out rows `out + order[t0 + t] * HD`; ids and topw become `[order[t0 + t] * 8 + k]`. Touches the id loads, the token-row reads, the combine writes and topw, the x prefetch, and the host loop offsets. | ids 2164-2168, 2249-2253; prepack_x 1303; load_b 1419-1456; loader L1 touch 1247-1248; combine 2068, 2092, 2283; prefetch 2287-2292; host 2452-2457; py 268-296 | **~340-380 us (5-6%)**, includes 1a | medium |
| 1c | argsort on 32-bit keys: the mask fits 32 bits; offset it to signed int32, which halves the radix passes. | py:228-238 | ~25 us | trivial |
| 2 | Build the route lists once per call, not once per CTA per launch: a small pre-kernel (or torch ops in the op) writes each launch's 32 counts, offsets and pair list (16 KB) to global memory; CTAs load them. In-kernel alternative: all 12 warps, and a ballot-per-expert scan instead of `match_any`. | 2241-2268, 1001-1044, 2305 | ~10 us per launch -> **~130-160 us (2-2.5%)** | medium |
| 3 | Batch the routing-id loads: the loop at cuh:2249-2253 is `#pragma unroll 1` with one `LDG` per iteration, used at once (SASS 0x720-0x790), i.e. ~17 dependent round trips per thread at 1024 tokens. Use int4 loads (2048 per launch, ~5 per thread, all in flight) or unroll 8. | 2162-2168, 2243-2253 | ~4-5 us per launch -> **~60-80 us (1%)** | trivial |
| 4 | No restore delay when the launch has no local work: `t_clear = gtime() + (S.n_active ? CLR_DELAY_NS : 0)`, or start the restore when the consumers reach combine. Removes the helper tail of empty / near-empty launches. | 1350 | ~5-8 us x 3 empty launches -> ~20 us | trivial |
| 5 | W-heavy tails (post / ack waits ~70 us per consumer warp in launch 3, combine tail ~30 us): the reducer's per-W13-unit `__threadfence()` + `atomicAdd` gates partial-buffer release. A `red.release.gpu` after the bar.sync 2 may be cheaper. The combine tail is load imbalance across CTAs. | 1990-1995, 1848, 2034 | not estimated (uncertain; tied to the schedule) | — |

- **Cheap set (1a + 1c + 3 + 4): ~200 us per call, ~3% (E).** All of it is local edits: py:228-296 plus the
  cuh lines above.
- **With 1b and 2: ~550-650 us per call, ~9% (E).** This roughly halves the ~850 us fixed part.
- Even with all of it, the empty launches would still cost ~5-8 us each, for launch, init and exit.
