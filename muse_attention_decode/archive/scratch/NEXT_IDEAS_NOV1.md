# Ideas for Nov 1+ (from Oct 31 findings)

## Biggest lever: q_len-8 consumers (v1f, v16s, v32s; v16f/v32f on the H200)
- v1f loop is consumer-bound even with L2 data (5.7 us warm vs 6.8 cold); per 64-key head-tile per WG ~1590 clk:
  softmax 595-709 (40%), full wait 130-330, wgmma issue/wait ~420, WG bar ~105, V^T ~40.
- Candidate directions:
  1. 128-key iterations (two ring slots per consumer step): halve per-iteration fixed costs (bar, fences, waits, max/alpha
     chain) -- registers: +16 (S f16) +8 (P) per thread; attn8g3 consumers have room? (launch bounds 512 -> 128 regs).
  2. Leaner gatherer (fewer instructions per cp.async: precomputed 32-bit offsets, fewer barrier ops) -> more issue slots
     for the 3 consumer warps per SMSP (gatherer ~17% of issue?). Measure the gatherer's instructions per tile first (ncu).
  3. Softmax: shuffle-free fast path when no row max moves (vote) -- v338 lost before; retry with the new breakdown and a
     lean code path (no code duplication of the element loop).
- v32s uses attn8g (2 consumers + transposer): ab83 tests attn8g3 (3 consumers).

## Batched sliding
- v16s/v32s: half-row (64 B) gathers + consumer-bound loops; d16s doubled cluster on the H100 layout (15 x C8 fit).

## Check with the H200 data (probe21/22/23, ab84)
- H200 gather ceilings (GTP23 random / sorted / half / pair-full), cluster tables (OCC23), decode-full math-off and unsorted
  deltas (ab84), sliding/full timelines (probe21/22).

## Consumer softmax latency (from the Oct 31 breakdown + ncu)
- Per iteration ~600 clk softmax = serial chain (hmax2 tree 5 levels, byte_perm, 2 shuffles, cvt/ceil/fmax, ex2 alpha, f16x2
  constants) ~145 clk raw latency (x2 under 4-warp contention) + ~70 element instructions (~280 clk shared issue).
- Software-pipeline the chain: commit QK(it+3) as its own group BEFORE PV(it); wait_group 1 -> run tile it+3's max/alpha chain
  while PV(it) runs; wait_group 0 before touching O (rescale) and P. (v292 tried a bigger overlap in attn8q: +5% -- retry
  only the chain, keep the element pass where it is.)
- Dead today: tile pairs (p387), hybrid MUFU exponentials (v388), deeper attn8g3 sliding flight (G3FL 6/8).

## Decode sliding/full compute (NEW, Oct 31 12:45)
- d16s loop is compute-bound: tile_l1 0.5-0.6 us per 64-key tile with ONE warp per SMSP (4-warp CTA, 1 CTA/SM). Options:
  (a) 8-warp attn_kernel variant for sliding (two tiles per iteration, warps 4-7 on tile it+1; NC = C x 4 contributions);
  (b) decode tile on FP8 wgmma: S^T = K.Q^T (m64n8k32, keys as M) and O^T = V^T.P^T (needs V^T transpose + P^T in smem).
