"""Patch a hybrid submission's external WGS kernel (_X_CUDA_SRC) with OKC_EPISS (off unless -DOKC_EPISS=1): the
phase-B epilogue (whole units and split-unit finishers alike: wgs_epi_tile<true>) also adds each route's sum of squares
of its y values (3 shuffles over the warp's 16 rows, one red.add.f32 per warp and token into this launch's ss copy,
as the non-WGS builds do), so the final pass needs ONE round trip per token: the active routes (bitmask + __fns, 4 at a
time) load ss, route weight and the thread's 8-column y slice together. The WGS final otherwise forms the sums itself
(two dependent L2 passes + 3 CTA syncs per token): H200 barrier -> final ~5-8.7 us at bs 256 (1-2 tokens per CTA).
usage: python tools/patch_episs.py in.py out.py [default]"""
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


rep("#ifndef OKC_FWARM\n", "#ifndef OKC_EPISS\n#define OKC_EPISS %d  // phase-B epilogue forms the route sums of squares (tools/patch_episs.py)\n#endif\n"
    "#ifndef OKC_EPISS2\n#define OKC_EPISS2 0  // EPISS: a CTA's two tokens' (token, route) pairs 4 at a time (one round trip for both)\n#endif\n#ifndef OKC_FWARM\n" % dflt)
rep("""#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
      }
    }""", """#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      const float v0f = d4[h] * w0, v1f = d4[2 + h] * w1;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), v0f);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), v1f);
      }
#if OKC_EPISS
      // this warp's 16 rows of the route's sum of squares (lanes g = 0..7 share token 2 t + h)
      float sq = tk < cnt ? v0f * v0f + v1f * v1f : 0.f;
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
      if (g == 0 && tk < cnt) atomicAdd(&ss_cur()[jst + tk], sq);
#endif
    }""")
rep("#if OKC_WGS && OKC_WGSFINSS\n", r"""#if OKC_WGS && OKC_EPISS
  // EPISS: one pass per token (the phase-B epilogues formed every route's sum of squares): thread = 8 columns; the
  // token's active routes 4 at a time, each with its ss, weight and y slice loaded together (one L2 round trip)
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    const int tk_beg = fpass ? (int)blockIdx.x : ((int)blockIdx.x < p.M ? (int)blockIdx.x : 0);
    const int tk_end = fpass ? p.M : tk_beg + 1;
#if OKC_EPISS2
    for (int tk0 = tk_beg; tk0 < tk_end; tk0 += 2 * (int)gridDim.x) {
      const int tk1 = tk0 + (int)gridDim.x;
      const bool has1 = fpass && tk1 < tk_end;
      unsigned m = 0;  // bits 0..7: token tk0's local routes, 8..15: token tk1's
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        m |= (S.pos[tk0 * 8 + sl] >= 0 ? 1u : 0u) << sl;
        if (has1) m |= (S.pos[tk1 * 8 + sl] >= 0 ? 1u : 0u) << (8 + sl);
      }
      const int nr = __popc(m);
      float acc0[8], acc1[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
      for (int c = 0; c < nr; c += 4) {  // (uniform over the CTA)
        float4 a[4], b[4];
        float r0[4], r1[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const bool act = c + k < nr;
          const int e = (int)__fns(m, 0, act ? c + k + 1 : 1);  // an active (token, route) bit (a valid row when !act)
          const int tk = e >= 8 ? tk1 : tk0, sl = e & 7;
          const int q = S.pos[tk * 8 + sl];
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 2;
          a[k] = __ldcg(src);
          b[k] = __ldcg(src + 1);
          const float rr = __ldg(p.topk_w + tk * 8 + sl) * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
          r0[k] = (act && e < 8) ? rr : 0.f;
          r1[k] = (act && e >= 8) ? rr : 0.f;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          acc0[0] += r0[k] * a[k].x; acc0[1] += r0[k] * a[k].y; acc0[2] += r0[k] * a[k].z; acc0[3] += r0[k] * a[k].w;
          acc0[4] += r0[k] * b[k].x; acc0[5] += r0[k] * b[k].y; acc0[6] += r0[k] * b[k].z; acc0[7] += r0[k] * b[k].w;
          acc1[0] += r1[k] * a[k].x; acc1[1] += r1[k] * a[k].y; acc1[2] += r1[k] * a[k].z; acc1[3] += r1[k] * a[k].w;
          acc1[4] += r1[k] * b[k].x; acc1[5] += r1[k] * b[k].y; acc1[6] += r1[k] * b[k].z; acc1[7] += r1[k] * b[k].w;
        }
      }
      uint4 o0, o1;
      uint32_t* ow0 = reinterpret_cast<uint32_t*>(&o0);
      uint32_t* ow1 = reinterpret_cast<uint32_t*>(&o1);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v0 = __floats2bfloat162_rn(acc0[2 * i], acc0[2 * i + 1]);
        __nv_bfloat162 v1 = __floats2bfloat162_rn(acc1[2 * i], acc1[2 * i + 1]);
        ow0[i] = *reinterpret_cast<uint32_t*>(&v0);
        ow1[i] = *reinterpret_cast<uint32_t*>(&v1);
      }
      if (fpass) *reinterpret_cast<uint4*>(p.out + (size_t)tk0 * HD + tid * 8) = o0;
      if (has1) *reinterpret_cast<uint4*>(p.out + (size_t)tk1 * HD + tid * 8) = o1;
#if OKC_PBP && OKC_PBPZF
      if (fpass) {  // PBP v1: this thread's 8 columns of every row it read back to zero (only it reads / writes them)
        for (unsigned mm = m; mm; mm &= mm - 1) {
          const int e = __ffs(mm) - 1;
          float4* dst = reinterpret_cast<float4*>(p.ybuf + (size_t)S.pos[(e >= 8 ? tk1 : tk0) * 8 + (e & 7)] * HD) + tid * 2;
          dst[0] = make_float4(0.f, 0.f, 0.f, 0.f);
          dst[1] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
#endif
    }
#else
    for (int tk = tk_beg; tk < tk_end; tk += gridDim.x) {
      unsigned m = 0;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) m |= (S.pos[tk * 8 + sl] >= 0 ? 1u : 0u) << sl;
      const int nr = __popc(m);
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
      for (int c = 0; c < nr; c += 4) {  // (uniform over the CTA)
        float4 a[4], b[4];
        float r[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const bool act = c + k < nr;
          const int sl = (int)__fns(m, 0, act ? c + k + 1 : 1);  // an active slot (a valid row when !act)
          const int q = S.pos[tk * 8 + sl];
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 2;
          a[k] = __ldcg(src);
          b[k] = __ldcg(src + 1);
          const float rr = __ldg(p.topk_w + tk * 8 + sl) * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
          r[k] = act ? rr : 0.f;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          acc[0] += r[k] * a[k].x; acc[1] += r[k] * a[k].y; acc[2] += r[k] * a[k].z; acc[3] += r[k] * a[k].w;
          acc[4] += r[k] * b[k].x; acc[5] += r[k] * b[k].y; acc[6] += r[k] * b[k].z; acc[7] += r[k] * b[k].w;
        }
      }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      if (fpass) *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
#if OKC_PBP && OKC_PBPZF
      if (fpass) {  // PBP v1: this thread's 8 columns of every row it read back to zero
        for (unsigned mm = m; mm; mm &= mm - 1) {
          float4* dst = reinterpret_cast<float4*>(p.ybuf + (size_t)S.pos[tk * 8 + __ffs(mm) - 1] * HD) + tid * 2;
          dst[0] = make_float4(0.f, 0.f, 0.f, 0.f);
          dst[1] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
#endif
    }
#endif
  }
#elif OKC_WGS && OKC_WGSFINSS
""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2], "default OKC_EPISS =", dflt)
