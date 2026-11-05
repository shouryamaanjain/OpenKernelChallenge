"""Patch the external WGS kernel source (its main CUDA_SRC only) with OKC_XREL (off unless -DOKC_XREL=1), and make
its WGS knobs overridable from the command line (it defines them unguarded).

OKC_XREL (v2): phase-A doneAs publishes move off the consumer warpgroups. At the end of a whole phase-A unit each
consumer WARP enqueues its own completion in shared memory (its lane 0, after __syncwarp, with st.release.cta): no
warpgroup bar.sync and no GPU-scope fence on the consumer side, and nothing added inside the stage loop (the kernel
sits at its 96-register cap: v1 enqueued from the deferred flush inside the loop and spilled 322 LDL/STL). A dedicated
release warp (__noinline__, scalar state) drains the 16 per-warp queues and publishes each batch with ONE
fence.acq_rel.gpu followed by relaxed red.add's (a release pattern, cumulative over the warps' stores observed through
the CTA-scope acquire). doneAs then counts warps: a phase-B stage is ready at 2 units x 16 warps = 32 (was 2 x 4 = 8).
A split unit's designated finisher (phase A) enqueues per warp the same way after its epilogue.

usage: python tools/patch_xrel.py in.py out.py"""
import re, sys

full = open(sys.argv[1]).read()
_a = full.index("\nCUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]  # the main CUDA source only (not the alternative sources stored as one-line strings)


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


# knobs overridable from the command line
for k in ("OKC_WGSNX", "OKC_WGSREORD", "OKC_GATHB", "OKC_WGSDFIN", "OKC_WGSFCI", "OKC_WGSGS", "OKC_WGSA", "OKC_WGSB", "OKC_DEBUG"):
    m = re.search(r"\n#define " + k + r" ([^\n]*)\n", src)
    assert m, k
    src = src.replace(m.group(0), "\n#ifndef " + k + "\n#define " + k + " " + m.group(1) + "\n#endif\n", 1)

# 1. one more warp (the release warp) in WGS builds
rep("constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);",
    "#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n#ifndef OKC_XRELNS\n#define OKC_XRELNS 64\n#endif\n"
    "#ifndef OKC_XRELB\n#define OKC_XRELB 16\n#endif\n#ifndef OKC_XRELT\n#define OKC_XRELT 2000\n#endif\n"
    "constexpr int NTL = NT + (OKC_WGS ? (OKC_XREL ? 96 : 64) : OKC_WS ? 32 : 0);")
# 2. shared-memory queues: one ring per consumer warp
rep("  int wglast[4];      // WGS: this warpgroup completed a split unit\n",
    "  int wglast[4];      // WGS: this warpgroup completed a split unit\n"
    "  int xrq[16][16];    // XREL: per-consumer-warp ring of doneAs indices to publish\n"
    "  int xrh[16];        // XREL: per-warp enqueue count (st.release.cta by the warp's lane 0)\n"
    "  int xrd[16];        // XREL: the warp finished phase A (no more enqueues)\n")
# 3. enqueue / done helpers and the release warp, before wgs_flush
rep("template <bool PB>\n__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {",
    r'''#if OKC_XREL
// XREL: this warp's phase-A completion of doneAs index idx (all lanes call it; lane 0 publishes at CTA scope after the
// warp's own stores, which __syncwarp orders). 16 entries per warp ring: a warp completes far fewer phase-A units
// per launch than the release warp can lag behind (it drains every few hundred ns)
__device__ __forceinline__ void xrel_enqueue(Smem& S, int idx) {
  __syncwarp();
  if ((threadIdx.x & 31) == 0) {
    const int w = threadIdx.x >> 5, h = S.xrh[w];
    S.xrq[w][h & 15] = idx;
    asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\n" ::"r"(smem_u32(&S.xrh[w])), "r"(h + 1) : "memory");
  }
}
__device__ __forceinline__ void xrel_done(Smem& S) {
  __syncwarp();
  if ((threadIdx.x & 31) == 0)
    asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\n" ::"r"(smem_u32(&S.xrd[threadIdx.x >> 5])), "r"(1) : "memory");
}
// the release warp (lane w watches consumer warp w): every batch -> one fence.acq_rel.gpu, then relaxed red.add's
__device__ __noinline__ void wgs_xrelease(const Params& p, Smem& S) {
  WS_JOIN();  // (the producers' join: barrier counts stay the same)
  const int ln = threadIdx.x & 31;
  int tl = 0;
  unsigned long long t_first = 0;
#pragma unroll 1
  for (;;) {
    int d = 1, h = 0;
    if (ln < 16) {
      asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\n" : "=r"(d) : "r"(smem_u32(&S.xrd[ln])) : "memory");
      asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\n" : "=r"(h) : "r"(smem_u32(&S.xrh[ln])) : "memory");
    }
    // batch: publish once at least OKC_XRELB warp completions are pending (one whole unit = 16), when every warp is
    // done, or when the oldest pending completion has waited OKC_XRELT ns (fewer GPU-scope fences than the base's 4
    // per unit: each fence costs the whole SM)
    int np = (ln < 16 && h > tl) ? h - tl : 0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) np += __shfl_xor_sync(0xffffffffu, np, o);
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (np == 0) t_first = 0;
    else if (t_first == 0) t_first = now;
    const bool alld = __all_sync(0xffffffffu, d);
    const unsigned pend = (np >= OKC_XRELB || (np > 0 && (alld || now - t_first >= OKC_XRELT))) ? 1u : 0u;
    if (pend) {
      t_first = 0;
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#pragma unroll 1
      for (; tl < h; ++tl)
        asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" ::"l"(p.doneAs + S.xrq[ln][tl & 15]) : "memory");
    } else if (alld && np == 0) {
      break;  // every consumer warp finished phase A and nothing is pending (xrd read before xrh: no lost entry)
    } else {
      __nanosleep(OKC_XRELNS);
    }
  }
}
#endif
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {''')
# 4. the designated finisher's phase-A publish (end of wgs_flush) -> per-warp enqueue (no bar.sync)
rep("  if (!PB) {\n    asm volatile(\"bar.sync %0, 128;\\n\" ::\"r\"(3 + wg) : \"memory\");\n"
    "    if (wt == 0) asm volatile(\"red.release.gpu.global.add.s32 [%0], %1;\\n\" ::\"l\"(p.doneAs + j * 16 + (ub >> 1)), \"r\"(1) : \"memory\");\n  }\n}",
    "  if (!PB) {\n#if OKC_XREL\n    xrel_enqueue(S, j * 16 + (ub >> 1));\n#else\n"
    "    asm volatile(\"bar.sync %0, 128;\\n\" ::\"r\"(3 + wg) : \"memory\");\n"
    "    if (wt == 0) asm volatile(\"red.release.gpu.global.add.s32 [%0], %1;\\n\" ::\"l\"(p.doneAs + j * 16 + (ub >> 1)), \"r\"(1) : \"memory\");\n"
    "#endif\n  }\n}")
# 5. whole phase-A unit: enqueue per warp right after the epilogue instead of the deferred warpgroup flush
rep("  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred",
    "#if OKC_XREL\n  if (!PB) xrel_enqueue(S, (u >> UBL) * 16 + ((u & ((1 << UBL) - 1)) >> 1));  // this warp's stores are issued\n#else\n"
    "  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred\n#endif")
# 6. end of phase A: every consumer warp marks itself done (after its last flush)
rep("    gs += s1 - s0;\n  }\n  wgs_flush<PB>(p, S, pd);\n}",
    "    gs += s1 - s0;\n  }\n  wgs_flush<PB>(p, S, pd);\n#if OKC_XREL\n  if (!PB) xrel_done(S);\n#endif\n}")
# 7. the phase-B x producer waits for 32 warp completions per stage under XREL
rep("      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }",
    "      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < (OKC_XREL ? 32 : 8)) __nanosleep(32); }")
# 8. dispatch the release warp; zero the counters at launch (thread 0, before the routing barrier)
rep("    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n    return;",
    "    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n"
    "#if OKC_XREL\n    else if (tid >= NT + 64) wgs_xrelease(p, S);\n#endif\n"
    "    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n    return;")
rep("    S.seq = 0;\n    S.fseq = 0;\n",
    "    S.seq = 0;\n    S.fseq = 0;\n#if OKC_WGS && OKC_XREL\n    for (int w = 0; w < 16; ++w) { S.xrh[w] = 0; S.xrd[w] = 0; }\n#endif\n")
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
