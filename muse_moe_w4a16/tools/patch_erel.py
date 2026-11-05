"""EREL / PFL2: more weight bytes in flight per SM on the external WGS kernel's 3-slot ring.

The consumers free a weight slot only at the start of the stage's last code group (lg == 3), i.e. a slot stays held
for ~3/4 of every stage after it landed, so of the 3 x 36 KB ring only ~2.3 stages are in flight per SM. On the H200
the W path's per-SM stream then caps near the fair DRAM share (N8 stages 1.00-1.04 us) and boundary stalls of some
CTAs are not absorbed by the others (stream ~4.1 TB/s vs 4.67).

-DOKC_EREL=k: for segments of at most k n-tiles (NTT <= k), the stage loads all four code groups (16 words per lane)
and its scales up front and frees the weight slot before any decode (+8 live registers: keep k small where the
accumulators are wide).
-DOKC_PFL2=K: the weight producer also issues cp.async.bulk.prefetch.L2 for the stage K positions ahead in the same
phase (from its OKC_PFL2F-th issued stage on, default 3: no extra bytes in the start-up burst), so that stage's TMA
later reads L2: more DRAM requests in flight per SM without ring space. OKC_PFL2H=1: the prefetch carries the weight
TMAs' L2 evict_first hint (default: no hint).
Hybrid file, _X_CUDA_SRC only; defaults 0 compile as before.
usage: python tools/patch_erel.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif",
    "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_EREL\n#define OKC_EREL 0  // tools/patch_erel.py\n#endif\n"
    "#ifndef OKC_PFL2\n#define OKC_PFL2 0\n#endif\n#ifndef OKC_PFL2F\n#define OKC_PFL2F 3\n#endif\n"
    "#ifndef OKC_PFL2H\n#define OKC_PFL2H 0\n#endif")
# consumer: every code group up front, then free the weight slot
rep("""#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      const uint2 scg = scs;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free
      }""", """    // EREL: all four code groups up front, the weight slot freed before any decode (otherwise it stays held until the
    // last group starts: ~3/4 of the stage with fewer bytes in flight)
    constexpr bool EREL_ON = OKC_EREL > 0 && NTT <= OKC_EREL;
    uint4 cwe1 = cwn, cwe2 = cwn, cwe3 = cwn;
    if constexpr (EREL_ON) {
      cwe1 = *reinterpret_cast<const uint4*>(pc + ((4 + wp) * 32 + lane) * 16);
      cwe2 = *reinterpret_cast<const uint4*>(pc + ((8 + wp) * 32 + lane) * 16);
      cwe3 = *reinterpret_cast<const uint4*>(pc + ((12 + wp) * 32 + lane) * 16);
      if (lane == 0) mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers
    }
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = !EREL_ON ? cwn : lg == 0 ? cwn : lg == 1 ? cwe1 : lg == 2 ? cwe2 : cwe3;
      const uint2 scg = scs;
      if (EREL_ON) {
      } else if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free
      }""")
# weight producer (the resumable run() variant): L2 prefetch K positions ahead in this phase
rep("""  #else
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"
                     ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_GB), "r"(smem_u32(bar)) L2H_ARG : "memory");
  #endif
        if (++ws == WGS_NS) { ws = 0; wph ^= 1; }""", """  #else
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"
                     ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_GB), "r"(smem_u32(bar)) L2H_ARG : "memory");
  #endif
#if OKC_PFL2
        // PFL2: the stage OKC_PFL2 positions ahead in this phase into L2 (its TMA then hits L2): more DRAM requests in
        // flight per SM without ring space
        if (n >= OKC_PFL2F && i + OKC_PFL2 < g1 - g0) {
          int gp = wgs_split(pb, g0, g1) + i + OKC_PFL2;
          if (gp >= g1) gp = g0 + (gp - g1);
          const int up = gp >> 4, stp = gp & 15, jp = up >> ubl, ubp = up & ((1 << ubl) - 1);
          const unsigned char* srcp = base + ((size_t)(((S.jE[jp] << ubl) + ubp) * 16 + stp)) * (size_t)WGS_GB;
#if OKC_PFL2H
          asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;\\n" ::"l"(srcp), "r"(WGS_GB),
                       "l"(0x12F0000000000000ull) : "memory");
#else
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\\n" ::"l"(srcp), "r"(WGS_GB) : "memory");
#endif
        }
#endif
        if (++ws == WGS_NS) { ws = 0; wph ^= 1; }""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
