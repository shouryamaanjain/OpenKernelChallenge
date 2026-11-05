"""XFIRST: the external WGS kernel's x producer issues this CTA's first phase-A x slices BEFORE the weight producer
issues any weight stage.

H200 xlab71 (bs32, all-N8 seed): w-tma0 4.4 us, x-tma0 6.1, first consumer stage 8.2 us. After the CTA join both
producers start together: the weight producer puts 3 x 36 KB in flight at once, and the x producer's xready poll and
its first x slices (L2 hits) then come back behind those bytes in the SM's response queue (~29 ns / KB): the
consumers wait ~3.8 us after the first weight TMA for their first x slice while the ring is full and the DRAM idles.
With XFIRST the x producer polls xready and issues its first OKC_XFIRST x stages, then arrives on named barrier 13;
the weight producer waits there after the join and only then issues its first weight stage. The x replies are small
(N_pad x 512 B per stage) and come back first.
-DOKC_XFIRST=k (k = x stages issued first, 1..3; default 0: as before). Hybrid file, _X_CUDA_SRC only. The resumable
x-producer loop is compiled only with XFIRST (the base build's code is unchanged).
usage: python tools/patch_xfirst.py in.py out.py"""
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


rep("#ifndef OKC_EARLYW\n#define OKC_EARLYW 0\n",
    "#ifndef OKC_XFIRST\n#define OKC_XFIRST 0  // tools/patch_xfirst.py: x stages issued before the first weight stage\n#endif\n"
    "#if OKC_XFIRST && OKC_EARLYW\n#error \"XFIRST and EARLYW are exclusive\"\n#endif\n"
    "#ifndef OKC_EARLYW\n#define OKC_EARLYW 0\n")
# weight producer: after the join, wait for the x producer's first slices (whole warp, then lanes 1-31 leave)
rep("""#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
#endif
  int ws = 0, n = 0;""", """#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#if OKC_XFIRST
  asm volatile("bar.sync 13, 64;\\n" ::: "memory");  // XFIRST: the x producer's first slices are issued
#endif
  if ((threadIdx.x & 31) != 0) return;
#endif
  int ws = 0, n = 0;""")
# x producer: resumable loop (XFIRST only)
old_x = """  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {"""
assert src.count(old_x) == 1
k0 = src.index(old_x)
k1 = src.index("\n#if OKC_XFAST\n// XFAST: this CTA's first phase-A stages' x slices", k0)
orig = src[k0:k1]
new_x = """  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#if OKC_XFIRST
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
  int pb = 0, i = 0, gs = -1, curj = -1, npad = 8;
  const __nv_bfloat16* jb = p.xA;
  // issue stages until n == limit (resumable: pb / i / gs / the current job persist)
  auto run = [&](int limit) {
#pragma unroll 1
    for (; pb < 2; ++pb, i = 0, gs = -1, curj = -1) {
      const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1];
      if (gs < 0) gs = wgs_split(pb, g0, g1);
      const int ubl = pb ? 4 : 5;
      const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
#pragma unroll 1
      for (; i < g1 - g0; ++i, ++gs, ++n) {
        if (n >= limit) return;
        if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
        const int u = gs >> 4, st = gs & 15;
        const int j = u >> ubl;
        if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
        if (j != curj) {
          curj = j;
          npad = ((S.jC[j] + 7) >> 3) << 3;
          jb = xsrc + (size_t)S.jrow[j] * HD;
          if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }  // every row gathered
        }
        // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
        if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < (OKC_XREL ? 32 : 8)) __nanosleep(32); }
        uint64_t* bar = S.bars + (OKC_MERGEF ? BW_F : BX_F) + xs;  // (MERGEF: the stage's one full barrier)
        if (n == 0) DBG2(5);
        const uint32_t bytes = (uint32_t)npad * 512u;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"
                     ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
        if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
      }
    }
  };
  // XFIRST: the first slices (and their xready poll) go out before any weight bytes are in flight on this SM
  if ((threadIdx.x & 31) == 0) run(OKC_XFIRST);
  __syncwarp();
  asm volatile("bar.arrive 13, 64;\\n" ::: "memory");  // the weight producer may start
  if ((threadIdx.x & 31) != 0) return;
  run(0x7fffffff);
}
#else
""" + orig[len("  WS_JOIN();  // routing tables and this CTA's stage ranges are ready\n"):] + "\n#endif"
src = src[:k0] + new_x + src[k1:]
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
