"""Patch the external WGS kernel with OKC_XFAST (off unless -DOKC_XFAST=1): a faster start.
 (1) The weight producer starts streaming as soon as this CTA's stage ranges are known (named barrier 8 with the x
     producer and the consumers) instead of after every consumer's phase-A x gather (WS_JOIN): its first TMA went out
     ~5-6 us after routing at bs 256.
 (2) The consumers build their CTA's first min(WGS_NX, phase-A stages) x slices themselves, straight from x (L2) into
     the x ring slots in the KPERM3 wgmma layout (one coalesced 16-B load per lane per row, four 4-B shared stores at
     the permuted positions: lane G of stage w holds pairs B(G) + 32 t, B a bit permutation of G), then arrive on the
     slots' full barriers; the x producer skips those stages. The first stages no longer wait for every CTA's gather of
     the job's rows (xready), which put the first consumer stage ~12 us into the kernel at bs 256 (H100).
usage: python tools/patch_xfast.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\nCUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n", "#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n")
# WS_JOIN without the weight producer under XFAST (it waits on barrier 8 instead)
rep('#define WS_JOIN() asm volatile("bar.sync 2, %0;\\n" ::"n"(NTL) : "memory")',
    '#define WS_JOIN() asm volatile("bar.sync 2, %0;\\n" ::"n"(NTL - ((OKC_WGS && OKC_XFAST) ? 32 : 0)) : "memory")')
# weight producer: wait for the ranges only
rep("__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {\n  WS_JOIN();  // routing tables and this CTA's stage ranges are ready\n",
    "__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {\n#if OKC_XFAST\n"
    "  asm volatile(\"bar.sync 8, %0;\\n\" ::\"n\"(NT + 64) : \"memory\");  // this CTA's stage ranges are ready (x producer)\n#else\n"
    "  WS_JOIN();  // routing tables and this CTA's stage ranges are ready\n#endif\n")
# x producer: publish the ranges on barrier 8, then skip the locally built stages
rep("  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);\n  __syncwarp();\n  WS_JOIN();  // routing tables and this CTA's stage ranges are ready\n",
    "  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);\n  __syncwarp();\n#if OKC_XFAST\n"
    "  asm volatile(\"bar.arrive 8, %0;\\n\" ::\"n\"(NT + 64) : \"memory\");  // ranges ready: weight producer + consumers\n#endif\n"
    "  WS_JOIN();  // routing tables and this CTA's stage ranges are ready\n")
rep("      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);\n      if (j != curj) {",
    "#if OKC_XFAST\n      if (pb == 0 && i < min(WGS_NX, g1 - g0)) {  // built by the consumers (wgs_xlocal): slot already full\n"
    "        if (++xs == WGS_NX) { xs = 0; xph ^= 1; }\n        continue;\n      }\n#endif\n"
    "      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);\n      if (j != curj) {")
# consumers' local build (defined before moe_fused), called after barrier 8, before the gather
rep("// phase A's x gather (all consumer threads of every CTA, once, at the start)",
    r'''#if OKC_XFAST
// XFAST: this CTA's first phase-A stages' x slices, built by the consumer threads from x straight into x ring slots
// 0 .. nb-1 (the slot layout the gather + TMA path produces: uint4 (r, G) of stage st at ((r >> 3) * 32 + G) * 8 + (r & 7),
// lane G holding the bf16 pairs B(G) + 32 t, B(G) = 8 ((G >> 1) & 3) + 2 (G >> 3) + (G & 1)); then the full barriers
__device__ void wgs_xlocal(const Params& p, Smem& S, unsigned char* ring) {
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int g0 = S.wgr[0], g1 = S.wgr[1], sp = wgs_split(0, g0, g1), nb = min(WGS_NX, g1 - g0);
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  for (int i = 0; i < nb; ++i) {
    const int gs = sp + i < g1 ? sp + i : g0 + (sp + i - g1);
    const int u = gs >> 4, st = gs & 15, j = u >> 5, cnt = S.jC[j];
    unsigned char* slot = xring + i * WGS_XS;
    for (int r = w; r < cnt; r += NW) {  // one row per warp: its stage slice, 512 B, one 16-B chunk per lane
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + st * 256) + lane);
      const unsigned e4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int P = 4 * lane + e, b = P & 31, t = P >> 5;               // pair P of the stage
        const int Gd = (b & 1) | ((b >> 3) << 1) | (((b >> 1) & 3) << 3);  // the lane whose B(G) is b
        *reinterpret_cast<unsigned*>(slot + ((((r >> 3) * 32 + Gd) * 8 + (r & 7)) * 16) + t * 4) = e4[e];
      }
    }
    for (int r = cnt + w; r < ((cnt + 7) >> 3) << 3; r += NW)  // padding rows: zeros, as in xA (never written there)
      *reinterpret_cast<uint4*>(slot + ((((r >> 3) * 32 + lane) * 8 + (r & 7)) * 16)) = make_uint4(0u, 0u, 0u, 0u);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // generic-proxy stores -> the wgmma's async reads
  CTA_SYNC();
  if (tid == 0)
    for (int i = 0; i < nb; ++i) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(S.bars + BX_F + i)) : "memory");
}
#endif
// phase A's x gather (all consumer threads of every CTA, once, at the start)''')
rep("  CTA_SYNC();\n  if (tid == 0) DBG2(1);\n",
    "  CTA_SYNC();\n  if (tid == 0) DBG2(1);\n#if OKC_XFAST\n"
    "  asm volatile(\"bar.sync 8, %0;\\n\" ::\"n\"(NT + 64) : \"memory\");  // this CTA's stage ranges (x producer)\n"
    "  wgs_xlocal(p, S, reinterpret_cast<unsigned char*>(xbuf));\n#endif\n")
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
