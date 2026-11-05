"""XPLB (WGS W path, phase B): when the x producer had to WAIT for a phase-B stage's doneAs (the phase-A units that
wrote its inter columns were not complete when it got there), the stage's x slice (contiguous in xB, L2-resident:
the phase-A epilogues store it with an L2 keep hint) is copied by the whole x-producer warp with plain loads +
st.shared instead of one TMA bulk copy: a bulk copy issued then completes in order behind the ~108 KB of weight
stages the weight producer issued meanwhile (~2-3 us on the H200), while plain L2-hit loads bypass the stream.
Only for slices of at most OKC_XPLB bytes (one warp copies 16 B per lane per load). The weight producer's arrival +
the weight TMA's bytes still complete the stage's (MERGEF) full barrier; the copy ends with fence.proxy.async and a
plain mbarrier arrival. Default 0 = unchanged. usage: python tools/patch_xplb.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()
ALT = src.index('_X_ALT_SRCS["helper0"]') if '_X_ALT_SRCS["helper0"]' in src else len(src)


def rep(a, b):
    global src
    k = src.find(a)
    assert 0 <= k < ALT, (a[:80], k)
    assert src.find(a, k + 1, ALT) < 0, ("not unique", a[:80])
    src = src[:k] + b + src[k + len(a):]


rep("#ifndef OKC_EPITANH\n", "#ifndef OKC_XPLB\n#define OKC_XPLB 0  // tools/patch_xplb.py: late phase-B x slices <= OKC_XPLB bytes by plain loads\n#endif\n#ifndef OKC_EPITANH\n")
rep("""  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;""", """  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#if OKC_XPLB
  static_assert(OKC_MERGEF, "XPLB: the plain arrival relies on MERGEF's 2-arrival full barrier");
  const int xl = threadIdx.x & 31;  // XPLB: the whole warp runs the loop (copies); lane 0 alone polls and issues TMA
#else
  if ((threadIdx.x & 31) != 0) return;
  constexpr int xl = 0;
#endif
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;""")
rep("""      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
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
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }""", """      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(OKC_WGSX & 8) && xl == 0) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }  // every row gathered
      }
      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
      bool waited = false;
      if (pb && !(OKC_WGSX & 8) && xl == 0) {
        const int tgt = OKC_XREL ? 32 : 8;
        if (ld_acquire(p.doneAs + j * 16 + st) < tgt) {
          waited = true;
          while (ld_acquire(p.doneAs + j * 16 + st) < tgt) __nanosleep(32);
        }
      }
      uint64_t* bar = S.bars + (OKC_MERGEF ? BW_F : BX_F) + xs;  // (MERGEF: the stage's one full barrier)
      if (n == 0 && xl == 0) DBG2(5);
      const uint32_t bytes = (uint32_t)npad * 512u;
#if OKC_XPLB
      waited = __shfl_sync(0xffffffffu, waited, 0) && bytes <= (uint32_t)OKC_XPLB;
      if (waited) {
        // every lane acquires the count itself (its loads are then ordered after the phase-A releases)
        if (xl != 0) (void)ld_acquire(p.doneAs + j * 16 + st);
        const uint4* s4 = reinterpret_cast<const uint4*>(jb + (size_t)st * npad * 256);
        uint4* d4 = reinterpret_cast<uint4*>(xring + xs * WGS_XS);
        const int n16 = (int)(bytes >> 4);
#pragma unroll 1
        for (int i0 = 0; i0 < n16; i0 += 32 * 8) {
          uint4 v[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int i = i0 + k * 32 + xl;
            v[k] = i < n16 ? __ldcg(s4 + i) : make_uint4(0u, 0u, 0u, 0u);
          }
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int i = i0 + k * 32 + xl;
            if (i < n16) d4[i] = v[k];
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");  // generic-proxy stores -> the wgmma's async reads
        __syncwarp();
        if (xl == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" ::"r"(smem_u32(bar)) : "memory");
      } else
#endif
      if (xl == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"
                     ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      }
#if OKC_XPLB
      __syncwarp();
#endif
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }""")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
