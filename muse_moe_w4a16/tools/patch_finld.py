"""FINLD: the external WGS kernel's final pass (OKC_WGSFINSS, one token per CTA round) with the token's active routes
compacted (up to 4: every token at bs <= 384 has few local routes; more fall back to the old loop), all their row
slices and route weights loaded at once (one L2 round trip instead of one per route and pass), the rows kept in
registers for the weighted sum (no second read), the route sums of squares reduced in lockstep (one butterfly for
all routes instead of a dependent 5-shuffle chain per route), and every thread summing the 16 warps' partials itself
(no tid < 8 step and no second CTA barrier). Hybrid file, _X_CUDA_SRC only; -DOKC_FINLD=1 (default 0).
usage: python tools/patch_finld.py in.py out.py"""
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


rep("#ifndef OKC_FIN2\n#define OKC_FIN2 0", "#ifndef OKC_FINLD\n#define OKC_FINLD 0  // tools/patch_finld.py\n#endif\n#ifndef OKC_FIN2\n#define OKC_FIN2 0")
rep("""    for (int tk = tk_beg; tk < tk_end; tk += gridDim.x) {
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
      float ps[8];""", """    for (int tk = tk_beg; tk < tk_end; tk += gridDim.x) {
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
#if OKC_FINLD
      unsigned am = 0u;  // the token's local routes (uniform over the CTA)
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) am |= qv[sl] >= 0 ? 1u << sl : 0u;
      if (__popc(am) <= 4) {
        const int na = __popc(am);
        float4 ra[4], rb[4];
        float tw[4], ps4[4];
        // the i-th active slot by static selects (a runtime index into qv[] would put it on the stack)
        int qa[4], sa[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { qa[i] = -1; sa[i] = 0; }
        {
          int c = 0;
#pragma unroll
          for (int sl = 0; sl < 8; ++sl)
            if (qv[sl] >= 0) {
#pragma unroll
              for (int i = 0; i < 4; ++i)
                if (c == i) { qa[i] = qv[sl]; sa[i] = sl; }
              ++c;
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          ra[i] = make_float4(0.f, 0.f, 0.f, 0.f);
          rb[i] = ra[i];
          tw[i] = 0.f;
          if (i < na) {
            const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qa[i] * HD) + tid * 2;
            ra[i] = __ldcg(src);
            rb[i] = __ldcg(src + 1);
            tw[i] = __ldg(p.topk_w + tk * 8 + sa[i]);
          }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
          ps4[i] = ra[i].x * ra[i].x + ra[i].y * ra[i].y + ra[i].z * ra[i].z + ra[i].w * ra[i].w +
                   rb[i].x * rb[i].x + rb[i].y * rb[i].y + rb[i].z * rb[i].z + rb[i].w * rb[i].w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
          for (int i = 0; i < 4; ++i) ps4[i] += __shfl_xor_sync(0xffffffffu, ps4[i], o);
        }
        if (lane == 0) {
#pragma unroll
          for (int i = 0; i < 4; ++i) red[warp * 8 + i] = ps4[i];
        }
        CTA_SYNC();
        float acc[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float tot = 0.f;
#pragma unroll
          for (int w = 0; w < NW; ++w) tot += red[w * 8 + i];
          const float r = i < na ? tw[i] * rsqrtf(tot * (1.f / HD) + 1e-8f) : 0.f;
          acc[0] += r * ra[i].x; acc[1] += r * ra[i].y; acc[2] += r * ra[i].z; acc[3] += r * ra[i].w;
          acc[4] += r * rb[i].x; acc[5] += r * rb[i].y; acc[6] += r * rb[i].z; acc[7] += r * rb[i].w;
        }
        uint4 o;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * k], acc[2 * k + 1]);
          ow[k] = *reinterpret_cast<uint32_t*>(&v);
        }
        if (fpass) *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
        CTA_SYNC();  // red is reused by the next token
        continue;
      }
#endif
      float ps[8];""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
