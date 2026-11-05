"""Patch an A-path submission (sub_v180f-style) with LEAN8 (bs <= 8 build: FASTD1 + IDXORD + DBG_NOW, no MPASS):
warp 0 -- which already holds all <= 64 routing ids after FASTD1 (idv[0], fid2) -- fills S.eid, counts the routes
per local expert (match_any + shared atomics), publishes the counter-set parity, arrives on named barrier 6 and goes
straight to its schedule (build_order) instead of waiting at three block-wide barriers (eid fill, counts) behind
the other warps; warps 1-11 meet on barrier 6 and skip the count loop. Local trace: warp 0 entered warp0_schedule
0.67 us after its early TMA, and its schedule gates the consumers. Without -DLEAN8 the build is unchanged.
usage: python tools/patch_lean8.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index('\nCUDA_SRC = r"""') + 1
_b = full.index('\n"""', _a + 20) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:200])
    src = src.replace(old, new)


rep("""#ifdef MOE_WU
  if (tid == 0) S.wun = 0;
#endif
  __syncthreads();
  // routing ids -> shared memory once (all loads in flight together), then counts with one shared atomic per
  // distinct expert per 32 ids (hot experts would serialize otherwise)
#pragma unroll
  for (int u = 0; u < NIDV; u++) {""", """#ifdef MOE_WU
  if (tid == 0) S.wun = 0;
#endif
#if defined(LEAN8) && defined(FASTD1) && defined(IDXORD) && defined(DBG_NOW) && !defined(MPASS) && !defined(WGATE)
  // LEAN8 (npairs <= 64): warp 0 owns the routing count and goes on to its schedule without the block barriers
  if (warp == 0) {
    const int le = idv[0] - p.local_start, le2 = fid2 - p.local_start;
    const bool v1 = lane < npairs && (unsigned)le < (unsigned)NEXP, v2 = 32 + lane < npairs && (unsigned)le2 < (unsigned)NEXP;
    if (lane < npairs) S.eid[lane] = v1 ? (unsigned char)le : (unsigned char)NEXP;
    if (32 + lane < npairs) S.eid[32 + lane] = v2 ? (unsigned char)le2 : (unsigned char)NEXP;
    __syncwarp();  // (S.cnt was zeroed by this warp's lanes before FASTD1)
    const unsigned m1 = __match_any_sync(FULL, v1 ? le : NEXP + 1 + lane);
    const unsigned m2 = __match_any_sync(FULL, v2 ? le2 : NEXP + 33 + lane);
    if (v1 && lane == __ffs(m1) - 1) atomicAdd(&S.cnt[le], __popc(m1));
    if (v2 && lane == __ffs(m2) - 1) atomicAdd(&S.cnt[le2], __popc(m2));
    if (lane == 0) {
      S.cpar = (int)(gen / gridDim.x & 1u);
      S.cbase = CSET0 + CSET * S.cpar;
      S.coff = (size_t)S.cpar * CROWS;
    }
    __syncwarp();
    asm volatile("bar.arrive 6, %0;" ::"n"(NTHREADS) : "memory");
  } else {
    asm volatile("bar.sync 6, %0;" ::"n"(NTHREADS) : "memory");
    if (blockIdx.x == gridDim.x - 1 && tid - 32 < CSET) p.ctrl[CSET0 + CSET - (S.cbase - CSET0) + tid - 32] = 0;
  }
#else
  __syncthreads();
  // routing ids -> shared memory once (all loads in flight together), then counts with one shared atomic per
  // distinct expert per 32 ids (hot experts would serialize otherwise)
#pragma unroll
  for (int u = 0; u < NIDV; u++) {""")
rep("""    if (e < NEXP && lane == __ffs(m) - 1) atomicAdd(&S.cnt[e], __popc(m));
  }
  __syncthreads();
#endif
#ifdef EDISP4""", """    if (e < NEXP && lane == __ffs(m) - 1) atomicAdd(&S.cnt[e], __popc(m));
  }
  __syncthreads();
#endif
#endif  // LEAN8
#ifdef EDISP4""")
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
