"""Patch a hybrid submission's external WGS kernel (_X_CUDA_SRC) with OKC_XS (start-up without the CTA-wide gather
join; off unless -DOKC_XS=1). H200 stamps (bs 256): routed 2.8 us, gather stored 7.4, released 8.7, first weight TMA
9.2, first x TMA 9.7, first consumer stage 11.5 (median): the DRAM idles for ~6 us while every CTA gathers its share of
x and waits for the slowest gatherer. With XS the consumers (wgs_xstart):
  1. wait for this CTA's stage ranges (named barrier 8, the x producer computes them as before);
  2. issue the loads of the x tiles of their first nb phase-A stages (nb <= 3, <= OKC_XSBYTES bytes of tiles: built
     straight into x ring slots 0 .. nb-1, the layout the gather + TMA path lands) AND of the CTA's gather share;
  3. only then release the weight producer (named barrier 10): its stages queue behind these loads in the SM's
     response FIFO (XFAST, Oct 30, issued the weights first and lost);
  4. store both, fence.proxy.async + consumer sync, arrive on the local tiles' full barriers, and hand the xready
     release to the x producer (named barrier 11) -- no consumer warp waits on the GPU-scope release, and stage 0
     never waits for the other CTAs' gathers (only stage nb onwards, through xready, as before).
usage: python tools/patch_xs.py in.py out.py [default]  (default: OKC_XS in the source, 0 = off)"""
import sys

full = open(sys.argv[1]).read()
dflt = int(sys.argv[3]) if len(sys.argv) > 3 else 0
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_FWARM\n", "#ifndef OKC_XS\n#define OKC_XS %d  // start-up without the gather join (tools/patch_xs.py)\n#endif\n"
    "#ifndef OKC_XSBYTES\n#define OKC_XSBYTES 32768  // XS: bytes of consumer-built x tiles, at most\n#endif\n#ifndef OKC_FWARM\n" % dflt)
rep("  int seq, fseq, preissued, preissuedB;\n",
    "  int seq, fseq, preissued, preissuedB;\n  int xsnb;          // XS: phase-A stages whose x tiles the consumers built (x ring slots 0 .. xsnb-1)\n")

# ---- weight producer (non-XFAST version): start when the consumers' start-up loads are out
rep("""#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
#endif
  int ws = 0, n = 0;
  uint32_t wph = 0;
  int pb = 0, i = 0, gs = -1;""", """#elif OKC_XS
  asm volatile("bar.sync 10, %0;\\n" ::"n"(NT + 32) : "memory");  // the consumers' start-up loads are out (FIFO order)
  if ((threadIdx.x & 31) != 0) return;
#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
#endif
  int ws = 0, n = 0;
  uint32_t wph = 0;
  int pb = 0, i = 0, gs = -1;""")

# ---- x producer: ranges -> barrier 8; after barrier 11 the xready release, then its loop (skipping the local tiles)
rep("""#if OKC_XFAST
  asm volatile("bar.arrive 8, %0;\\n" ::"n"(NT + 64) : "memory");  // ranges ready: weight producer + consumers
#endif
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;""", """#if OKC_XFAST
  asm volatile("bar.arrive 8, %0;\\n" ::"n"(NT + 64) : "memory");  // ranges ready: weight producer + consumers
#endif
#if OKC_XS
  __threadfence_block();
  asm volatile("bar.arrive 8, %0;\\n" ::"n"(NT + 32) : "memory");  // ranges ready (consumers)
  asm volatile("bar.sync 11, %0;\\n" ::"n"(NT + 32) : "memory");   // the consumers' start-up stores are done
  if ((threadIdx.x & 31) != 0) return;
  {  // this CTA's gathered rows into xready (release: the consumers' stores are ordered before by barrier 11)
    const int nj = S.njF + S.njS, R = S.jrow[nj];
    const float rG = __fdividef(1.f, (float)gridDim.x);
    const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
  const int xsnb = S.xsnb;
#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
#endif
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;""")
rep("""#if OKC_XFAST
      if (pb == 0 && i < min(WGS_NX, g1 - g0)) {  // built by the consumers (wgs_xlocal): slot already full
        if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
        continue;
      }
#endif""", """#if OKC_XFAST
      if (pb == 0 && i < min(WGS_NX, g1 - g0)) {  // built by the consumers (wgs_xlocal): slot already full
        if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
        continue;
      }
#endif
#if OKC_XS
      if (pb == 0 && i < xsnb) {  // built by the consumers (wgs_xstart): slot already full
        if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
        continue;
      }
#endif""")

# ---- the consumers' start-up (before wgs_gather's definition)
xstart = r"""#if OKC_XS
static_assert(OKC_WGS && !OKC_XFAST && !OKC_EARLYW && !OKC_GATHV && WGS_NX == 3, "XS: WGS build, KPERM3 gather, 3 x slots");
constexpr int XS_LI = 4;  // local x items (stage, row) per consumer warp, at most: OKC_XSBYTES / 512 rows / NW warps
static_assert(OKC_XSBYTES / 512 <= XS_LI * NW, "XS: items per warp");
constexpr int XS_GB = 4;  // gather rows per batch (registers: the start-up runs under the consumers' 96-register cap)
// one batch of this CTA's gather share (wgs_gather's KPERM3 path): loads into v, destinations (uint4 index in xA, or
// ~0u) into dv
__device__ __forceinline__ void xs_gload(const Params& p, const Smem& S, int qb, int q1, int& j, uint4 (&v)[XS_GB],
                                         uint32_t (&dv)[XS_GB]) {
  const int tid = threadIdx.x, G = tid & 31;
#pragma unroll
  for (int k = 0; k < XS_GB; ++k) {
    const int q = qb + k;
    dv[k] = 0xFFFFFFFFu;
    v[k] = make_uint4(0u, 0u, 0u, 0u);
    if (q < q1) {
      while (S.jrow[j + 1] <= q) ++j;
      const int r = q - S.jrow[j], cnt = S.jC[j];
      if (r < cnt) {
        const int ntt = (cnt + 7) >> 3;
        dv[k] = (uint32_t)(S.jrow[j] * (HD / 8)) + (uint32_t)((((tid >> 5) * ntt + (r >> 3)) * 32 + G) * 8 + (r & 7));
        const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256)
                               + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
        v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
      }
    }
  }
}
__device__ __forceinline__ void xs_gstore(const Params& p, const uint4 (&v)[XS_GB], const uint32_t (&dv)[XS_GB]) {
#pragma unroll
  for (int k = 0; k < XS_GB; ++k)
    if (dv[k] != 0xFFFFFFFFu) reinterpret_cast<uint4*>(p.xA)[dv[k]] = v[k];
}
// XS start-up (consumers; see tools/patch_xs.py): local x tiles of the first nb stages + this CTA's gather share
__device__ void wgs_xstart(const Params& p, Smem& S, unsigned char* ring) {
  const int tid = threadIdx.x, w = WARP_IDX(tid), lane = tid & 31;
  asm volatile("bar.sync 8, %0;\n" ::"n"(NT + 32) : "memory");  // this CTA's stage ranges (x producer)
  const int g0 = S.wgr[0], g1 = S.wgr[1], sp = wgs_split(0, g0, g1);
  // the first (up to) 3 stages of this CTA's phase-A sequence ([sp, g1) then [g0, sp)) whose tiles fit the budget
  int nb = 0, bytes = 0, c1 = 0, c2 = 0, c3 = 0, j0 = 0, j1 = 0, j2 = 0, t0 = 0, t1 = 0, t2 = 0;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    if (i == nb && i < g1 - g0) {
      const int gs = sp + i < g1 ? sp + i : g0 + (sp + i - g1);
      const int j = gs >> 9, cnt = S.jC[j], npad = ((cnt + 7) >> 3) << 3;  // (unit gs >> 4, job unit >> 5)
      if (bytes + npad * 512 <= OKC_XSBYTES) {
        bytes += npad * 512;
        nb = i + 1;
        if (i == 0) { j0 = j; t0 = gs & 15; c1 = cnt; c2 = cnt; c3 = cnt; }
        if (i == 1) { j1 = j; t1 = gs & 15; c2 = c1 + cnt; c3 = c2; }
        if (i == 2) { j2 = j; t2 = gs & 15; c3 = c2 + cnt; }
      }
    }
  }
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  // KPERM3: lane G of a (stage, row) item holds the bf16 pairs B(G) + 32 t, t = 0..3, of the row's 256-K slice
  const int Bw = 8 * ((lane >> 1) & 3) + 2 * (lane >> 3) + (lane & 1);
  uint4 lv[XS_LI];
  uint32_t lo[XS_LI];
#pragma unroll
  for (int m = 0; m < XS_LI; ++m) {
    const int k = w + NW * m;
    lo[m] = 0xFFFFFFFFu;
    lv[m] = make_uint4(0u, 0u, 0u, 0u);
    if (k < c3) {
      const int i = k < c1 ? 0 : (k < c2 ? 1 : 2);
      const int r = k - (i == 0 ? 0 : (i == 1 ? c1 : c2));
      const int j = i == 0 ? j0 : (i == 1 ? j1 : j2);
      const int st = i == 0 ? t0 : (i == 1 ? t1 : t2);
      const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + st * 256) + Bw;
      lv[m] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
      lo[m] = (uint32_t)(i * WGS_XS + (((r >> 3) * 32 + lane) * 8 + (r & 7)) * 16);
    }
  }
  // this CTA's gather share: the first batch's loads go out with the local ones
  const int nj = S.njF + S.njS;
  const int R = S.jrow[nj];
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
  uint4 v[XS_GB];
  uint32_t dv[XS_GB];
  xs_gload(p, S, q0, q1, j, v, dv);
  // every start-up load of this warp is out: the weight producer may start (its stages queue behind them)
  asm volatile("bar.arrive 10, %0;\n" ::"n"(NT + 32) : "memory");
  // local tiles: real rows, then zero padding rows (as in xA, where padding rows are never written)
#pragma unroll
  for (int m = 0; m < XS_LI; ++m)
    if (lo[m] != 0xFFFFFFFFu)
      asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"r"(xring_s + lo[m]), "r"(lv[m].x), "r"(lv[m].y),
                   "r"(lv[m].z), "r"(lv[m].w) : "memory");
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    if (i < nb) {
      const int cnt = i == 0 ? c1 : (i == 1 ? c2 - c1 : c3 - c2);
      const int npad = ((cnt + 7) >> 3) << 3;
      for (int r = cnt + w; r < npad; r += NW)
        asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};\n"
                     ::"r"(xring_s + (uint32_t)(i * WGS_XS + (((r >> 3) * 32 + lane) * 8 + (r & 7)) * 16)), "r"(0u) : "memory");
    }
  }
  xs_gstore(p, v, dv);
#pragma unroll 1
  for (int qb = q0 + XS_GB; qb < q1; qb += XS_GB) {
    xs_gload(p, S, qb, q1, j, v, dv);
    xs_gstore(p, v, dv);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // generic-proxy stores -> the wgmma's async reads
  CTA_SYNC();
  if (tid == 0) {
    S.xsnb = nb;
    for (int i = 0; i < nb; ++i) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(S.bars + BX_F + i)) : "memory");
    DBG2(3);
  }
  // the x producer publishes this CTA's gathered rows (xready) and streams stage nb onwards (S.xsnb: ordered by the
  // barrier)
  asm volatile("bar.arrive 11, %0;\n" ::"n"(NT + 32) : "memory");
}
#endif
"""
rep("// phase A's x gather (all consumer threads of every CTA, once, at the start): this CTA's share of the jobs' padded rows\n",
    xstart + "// phase A's x gather (all consumer threads of every CTA, once, at the start): this CTA's share of the jobs' padded rows\n")

# ---- consumers: XS start-up instead of the gather + CTA-wide join
rep("""  wgs_gather(p, S);
  DBG(7);
  WS_JOIN();
  DBG(6);""", """#if OKC_XS
  wgs_xstart(p, S, reinterpret_cast<unsigned char*>(xbuf));
  DBG(7);
#else
  wgs_gather(p, S);
  DBG(7);
  WS_JOIN();
#endif
  DBG(6);""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2], "default OKC_XS =", dflt)
