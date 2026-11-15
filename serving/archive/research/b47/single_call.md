# Batch 47 job B: single-call lending (an aliased slot instead of the borrower's second call)

**Labels:**
- V = verified in source (wt-g kernels, Nov 15);
- M = measured (CPU, recorded routing);
- E = estimate.

**Files:**
- `alias_check.py` + log (part 1);
- `plan_grid_time.py` + log (the gain, shared with job C).

## Answer first
- **Viable.** At 16,384 rows the borrower has at least one local expert with zero routes in **77.7%** of loans
  (89.0% at 8,192 rows; M).
- **Kernel change:** local and mechanical. Every weight address comes from one of 7 expressions plus one
  tensor-map coordinate site (+ 4 tensor maps), and the scales load once at kernel start. Details in part 2.
- **Gain** (time models, job C): slowest-rank time at the best two-call setting is 0.756 / 0.797 of no lending
  (models T1 / T2). Single-call takes that to **0.739 / 0.789**: about **-0.04..-0.09 ms per layer**, 2.6-5 ms per
  16K pass, **+0.25..+0.5% score (E)**.
  - That holds with 22% of loans still on two calls.
  - Restricting borrowers to ranks with a free slot would recover most of the rest.
- **It removes the whole 0.29 ms** at once: the second persistent launch, the layout kernels, the 1-block pack, the
  index_select / index_add and the extra bf16 rounding.
- **It cuts the scratch from 0.9 GB to 28 MB:** one expert's tables, no longer the 32-expert shape the second
  call's `TensorMatcher` forced.

## 1. How often a borrower has a free slot (M; current plan, and (6, 2, 256, 256))
| Pass | Loans | Borrower has a zero-route local expert | Least-used expert otherwise (p10 / median / p90 routes) |
|---|---|---|---|
| 16,384 rows, current constants | 19,348 | **77.7%** | 1 / 3 / 15 |
| 16,384 rows, (6, 2, 256, 256) | 25,444 | 77.4% | 1 / 3 / 14 |
| 8,192 rows, current constants | 41,171 | **89.0%** | 1 / 2 / 9 |
| 8,192 rows, (6, 2, 256, 256) | 53,540 | 88.6% | 1 / 2 / 9 |

- Mean routes per expert are 512 (16K) and 256 (8K). Across all (rank, layer), 75.6% (16K) / 86.9% (8K) have a free
  slot.
- **When there is no free slot,** the least-used expert carries a median of 3 routes (p90 15). Evicting it costs a
  second call for a handful of routes, i.e. the same fixed cost we want gone.
- **Better:**
  - **(a)** pick the borrower as the idlest rank that has a zero-route expert. Free slots are common on idle ranks,
    so the balance cost is small (not simulated; E);
  - or **(b)** keep today's two-call path for the remaining ~22%. That is what the gain numbers above assume.

## 2. Kernel sites that turn a local expert index into weights or scales (V; `nvfp4_experts*.cuh`)
**Raw-pointer bulk TMA (`tma_load_ef`, 1-D `cp.async.bulk` from `p.w1/p.w2 + (e * NMT + mt) * ASTG`):**

| Line | Where |
|---|---|
| nvfp4_experts.cuh:455 | early first-stage load, A path (`e = S.order / S.vord`) |
| :750 | `emit` (producer), the A-stage `base` for both banks; used at :774 / :776 |
| :1804 | first item's stage (kernel start) |
| :1818 | second item's stage |
| :1908 | A-only early load (`e = __fns(lm, ...)`) |
| :2003 | `stag2` load (`S.stag2_e`) |

**Tensor-map W stages:**
- :783: `tma_load3_ef(dst, tm, 0, st, d.e * (ph == 0 ? NMT1 : NMT2) + d.mt, ...)`.
- The 4 maps (w13 / w2, normal / wide) are built over the whole bank in `shared_params`
  (nvfp4_experts_launch.cuh:62-82: `dims[3] = {GRAN/8, 32, NEXP * NMT}`).
- They are passed as 4 `__grid_constant__` kernel parameters (nvfp4_experts.cuh:1829-1834, launch.cuh:184 / 252), and
  down to `producer(...)` (:731-740, call at :2018).

**Scales:**
- :1980-1981: `cp_async4(S.gs1 + i, p.gs1 + i)` for i < NEXP at kernel start.
- After that, only shared memory is read (`S.gs1[d.e]` / `S.gs2[d.e]` at :1154, :1164, :1187, :1214).

**Nothing else reads weights by expert index.**
- The other `tma_load` (:894) and `prefetch_l2` (:1996) touch token tiles and hidden states.
- The routes file (`nvfp4_experts_routes.cuh`) only lays out ids.

**The smallest change** (local, about 30 lines in the kernel and 20 on the host):
1. **`Params`:** add `int alias_e` (-1 = none), `const uint8_t* aw1, *aw2` (the scratch slot's two tables) and
   `const float* ags` (its two scales).
2. **Raw-pointer sites:** one inline helper,
   `wsrc(p, ph, e, mt) = e == p.alias_e ? (ph ? p.aw2 : p.aw1) + mt * ASTG : (ph ? p.w2 : p.w1) + (e * NMT + mt) * ASTG`,
   replacing the 7 expressions.
3. **W stages:** 4 more `__grid_constant__` maps, built over the 1-expert scratch with `dims[2] = NMT1 / NMT2`.
   - At :782-783: `tm = d.e == p.alias_e ? alias map : map`; coordinate `d.mt` for the alias, otherwise
     `d.e * NMT + d.mt`.
   - That adds 4 kernel parameters, 4 producer parameters and 2 launch sites. Parameter space goes +512 B, far under
     the 4 KB limit.
   - When there is no alias, pass the normal maps twice.
   - The alternative of forcing the alias expert onto the A path avoids the maps but would run a 1-7K-route expert
     without wide tiles. Not recommended.
4. **Scales (:1980-1981):** `p.gs1 + i` becomes `i == p.alias_e ? p.ags : p.gs1 + i` (and `p.ags + 1` for gs2).
5. **Host and Python:**
   - **Mask kernel:** remap the taken routes' ids to `local_start + alias_slot` instead of packing rows. The borrower
     then runs ONE call over all rows.
   - **`_pull`:** copies into a `[1, NMT, 32, GRAN]` scratch (28 MB). The 0.9 GB 32-slot scratch goes away.
   - **Launch file:** a second, optional set of operands with its own `TensorMatcher({1, NMT1, 32, GRAN})`.
6. **Invariants to test (rig):**
   - the aliased slot has zero own routes (assert in the mask kernel, or plan only with a verified free slot);
   - outputs bit-identical to the two-call path except the final bf16 rounding. The single call sums the borrowed
     route in fp32 with the rest, which is one rounding fewer.
- **Also possible later:** the TMA could read the donor's table directly through the IPC mapping (no pull). DWDP's
  TMA gather reaches peer bandwidth, but our W stages expect HBM latency. Not first.

## 3. Where the fixed ~0.29 ms of the second call comes from (reading only; needs one nsys trace to apportion)
**Fit of the 3 borrowers:** +1,051 -> +0.52 ms, +2,878 -> +0.92, +7,320 -> +2.02 gives **0.27 ms + 239 ns per
borrowed route**, against 207 ns in the main call. So there is also +32 ns per borrowed route.

| Piece | Fixed or per route | Estimate (E) | Note |
|---|---|---|---|
| **The pull itself (rig only)** | fixed | **~50 us** | On the shared H100 the 28 MB D2D is an SM kernel (your probe), so it serializes with the persistent main call. On the judge it is a copy engine and hidden. **The judge's fixed cost is probably ~0.24 ms.** |
| Second persistent launch: 132 CTAs with max shared memory, warp-0 schedule build on cold L2, first weight stages | fixed | 20-40 us | `moe_kernel` start: schedule, cp.async of constants, early stage loads |
| Single-expert phase dependency: the last pass's w2 units wait for all 512 w13 m-tiles | fixed | 15-30 us | the main call hides this across 32 experts |
| Sentinel restore of the main call's last launch (up to ~7K pairs x 8-16 KB, one pair per helper poll, 8 us delay) | fixed | 0-60 us exposed | hidden when the borrowed launch is long; exposed for small borrows (:986-1060) |
| Layout kernels (`route_counts`, `route_starts` 1 block, `route_rows`) | fixed | 10-20 us | launch.cuh:165-172 |
| Empty launches: `num_launches` comes from `num_slots x 8`, but every slot holds one route | fixed | 1.5 us each (0-7) | `_route_table_ints` |
| `pack_borrowed_rows`: one 1024-thread block, 16K rows x 8 ids, two passes, thread-strided reads | fixed | 20-40 us | one SM's L2 bandwidth |
| `index_select` (N x 8 KB) + `index_add_` (N x 8 KB read-modify-write, atomics) | per route | ~10-20 ns/route | about the +32 ns per borrowed route |

**What is worth attacking:**
- **Aliasing removes every row** of this table except the rig-only pull. That is the reason to do it rather than
  shave pieces.
- **If aliasing is not done**, in order:
  1. measure on the judge, since about 50 us of today's 0.29 ms is the rig's SM-copy artifact;
  2. fold `index_select` into the call (the route-row build already reads x through `row_token`: pass the taken
     rows' indices directly);
  3. add an accumulate combine that writes into `partial` (no `index_add_`, one rounding fewer);
  4. make the pack a grid-wide two-pass prefix, or produce the borrowed rows in the mask kernel's pass;
  5. compute the borrowed call's launch count from `num_slots`, not `num_slots x 8`.
- Together, 2-5 are worth about 60-100 us of the ~240 us (E). Most of the remainder is the second persistent
  launch's structure, which only the single call removes.
- **To apportion it exactly:** one nsys trace of a borrower layer on the H100 (main call end to `index_add_` end),
  with borrows of about 0 / 1K / 4K routes.
