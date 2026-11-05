"""GATHC: the external WGS kernel's phase-A x gather wrote xA with one 16-B store per lane at a 128-B stride (lane G of
row r lands in uint4 ((st * ntt + r / 8) * 32 + G) * 8 + r % 8): every warp store touched 32 lines, ~2700 partial-line
writes per CTA at bs256 under grid-80 emulation, and the gather took 3.6-4.6 us from entry to its stores there (the
weight producer waits for it). With -DOKC_GATHC=1 the work unit is an (8-row group, stage) block, which is one
contiguous 4 KB of xA: a warp loads the block's 8 rows x 4 words per lane (32 loads, then the stores), and writes it
as 8 x 512-B coalesced stores (lane = (G low bits, row in group): uint4 G * 8 + rr). Padding rows are written as zeros.
xready now counts blocks (a job is gathered when it reaches 2 * npad = 16 stages x npad / 8 groups).
Hybrid file, _X_CUDA_SRC only; -DOKC_GATHC=1 (default 0: the code compiles as before).
usage: python tools/patch_gathc.py in.py out.py"""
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


rep("#ifndef OKC_GATHV\n#define OKC_GATHV 0\n#endif",
    "#ifndef OKC_GATHV\n#define OKC_GATHV 0\n#endif\n#ifndef OKC_GATHC\n#define OKC_GATHC 0  // tools/patch_gathc.py\n#endif")
# the coalesced block gather, compiled in front of the row gather (which it replaces)
rep("""__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;""", """#if OKC_GATHC
// GATHC: (8-row group, stage) blocks, each a contiguous 4 KB of xA, split evenly over the CTAs; warp w of the CTA takes
// blocks b0 + w, b0 + w + NW, ...: 32 loads per lane (8 x 4 words of its row), then 8 coalesced 16-B stores
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid), nj = S.njF + S.njS;
  const int NB = S.jrow[nj] * 2;  // padded rows / 8 groups x 16 stages
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int b0 = muldiv_g(NB, blockIdx.x, gridDim.x, rG), b1 = muldiv_g(NB, blockIdx.x + 1, gridDim.x, rG);
  const int rr = lane & 7;
  int j = 0;
#pragma unroll 1
  for (int b = b0 + warp; b < b1; b += NW) {
    const int jg = b >> 4, st = b & 15;
    while ((S.jrow[j + 1] >> 3) <= jg) ++j;  // (b grows per warp: j only moves forward)
    const int g = jg - (S.jrow[j] >> 3), cnt = S.jC[j], ntt = (cnt + 7) >> 3, r = g * 8 + rr;
#if OKC_GATHC == 2
    // GATHC 2: each of the block's 8 rows as one coalesced 512-B load (16 B per lane), transposed through this warp's
    // 8 x 132-word scratch in the (still idle) weight ring: rows 528 B apart (16-B aligned, reads 2-way conflicted)
    {
      uint32_t* scr = reinterpret_cast<uint32_t*>(S.xbuf_ptr) + warp * (8 * 132);
      uint4 rv[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int rk = g * 8 + k;
        rv[k] = rk < cnt ? __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + rk] >> 3) * HD + st * 256) + lane)
                         : make_uint4(0u, 0u, 0u, 0u);
      }
      __syncwarp();  // (the previous block's scratch reads are done)
#pragma unroll
      for (int k = 0; k < 8; ++k) *reinterpret_cast<uint4*>(scr + k * 132 + lane * 4) = rv[k];
      __syncwarp();
      uint4* dst2 = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + (size_t)(st * ntt + g) * 256;
#pragma unroll
      for (int i = 0; i < 8; ++i) {  // read back transposed and store at once (no 32-register staging array)
        const int G = 4 * i + (lane >> 3), B = 8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1);
        dst2[i * 32 + lane] = make_uint4(scr[rr * 132 + B], scr[rr * 132 + B + 32], scr[rr * 132 + B + 64], scr[rr * 132 + B + 96]);
      }
    }
#else
    uint32_t v[8][4];
    const bool real = r < cnt;
    const unsigned* xs = reinterpret_cast<const unsigned*>(p.x + (size_t)(real ? (S.ent[S.jS[j] + r] >> 3) : 0) * HD + st * 256);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int G = 4 * i + (lane >> 3), B = 8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1);
#pragma unroll
      for (int t = 0; t < 4; ++t) v[i][t] = real ? __ldg(xs + B + 32 * t) : 0u;
    }
    uint4* dst = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + (size_t)(st * ntt + g) * 256;
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i * 32 + lane] = make_uint4(v[i][0], v[i][1], v[i][2], v[i][3]);
#endif
  }
  CTA_SYNC();
  if (tid == 0) DBG2(3);
  if (tid == 0) {  // this CTA's blocks per job (release: the CTA's stores are ordered before by the barrier)
    int jj = 0;
    for (int b = b0; b < b1;) {
      const int jg = b >> 4;
      while ((S.jrow[jj + 1] >> 3) <= jg) ++jj;
      const int e = min(b1, (S.jrow[jj + 1] >> 3) * 16);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.xready + jj), "r"(e - b) : "memory");
      b = e;
    }
    DBG2(4);
  }
}
#else
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;""")
rep("""    DBG2(4);
  }
}
// Work left from the previous segment""", """    DBG2(4);
  }
}
#endif
// Work left from the previous segment""")
# the x producer: a job is complete at 2 * npad blocks
rep("""        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }  // every row gathered""",
    """        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < (OKC_GATHC ? 2 * npad : npad)) __nanosleep(32); }  // every row gathered""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
