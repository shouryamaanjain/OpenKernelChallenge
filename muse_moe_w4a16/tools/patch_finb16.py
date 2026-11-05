"""OKC_FINB16 (external WGS kernel, default 0 = unchanged): the phase-B epilogue stores y (already scaled by
(1 + w) * gs) as BF16 instead of FP32 (SGLang's kernel also hands y to its norm in BF16), and the final pass reads
each local route's y row ONCE (one 16-B load per thread and route, 8 columns) into registers, forms the sums of
squares from those registers and the weighted sum from the same registers: half the bytes and one L2 round trip
per token instead of two (the old pass 2 re-read the rows); the route weights load with the rows.
usage: python tools/patch_finb16.py in.py out.py"""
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


rep("#define OKC_WGSFINSS 1", "#ifndef OKC_FINB16\n#define OKC_FINB16 0  // tools/patch_finb16.py: y in BF16, final pass reads each row once\n#endif\n#define OKC_WGSFINSS 1")
# epilogue: y rows in BF16 (the first half of the FP32 ybuf region; the fixup area after it is unchanged)
rep("""        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);""",
    """#if OKC_FINB16
        __nv_bfloat16* yb16 = reinterpret_cast<__nv_bfloat16*>(p.ybuf);
        st_keep_bf16(yb16 + ((size_t)(jst + tk) * HD + n0), __float2bfloat16(d4[h] * w0));
        st_keep_bf16(yb16 + ((size_t)(jst + tk) * HD + n0 + 8), __float2bfloat16(d4[2 + h] * w1));
#else
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
#endif""")
# final pass (the per-token branch): one read per route into registers
old_fin = """    for (int tk = tk_beg; tk < tk_end; tk += gridDim.x) {
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
      float ps[8];"""
new_fin = """#if OKC_FINB16
    for (int tk = tk_beg; tk < tk_end; tk += gridDim.x) {
      // the token's local routes as a slot mask (uniform over the CTA); the first four stay in registers (k-th set
      // bit by __fns: no dynamic register indexing), any further ones (rare) are read twice as before
      unsigned m = 0;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) m |= (S.pos[tk * 8 + sl] >= 0 ? 1u : 0u) << sl;
      const int nl = __popc(m);
      int qk[8];
      float wk[8];
      uint4 yr[4];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int sl = k < nl ? (int)__fns(m, 0, k + 1) : 0;
        qk[k] = k < nl ? (int)S.pos[tk * 8 + sl] : -1;
        wk[k] = k < nl ? __ldg(p.topk_w + tk * 8 + sl) : 0.f;
      }
      const __nv_bfloat16* yb16 = reinterpret_cast<const __nv_bfloat16*>(p.ybuf);
#pragma unroll
      for (int k = 0; k < 4; ++k)
        yr[k] = qk[k] >= 0 ? __ldcg(reinterpret_cast<const uint4*>(yb16 + (size_t)qk[k] * HD) + tid) : make_uint4(0u, 0u, 0u, 0u);
      float ps[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        uint4 v = k < 4 ? yr[k & 3] : make_uint4(0u, 0u, 0u, 0u);
        if (k >= 4 && qk[k] >= 0) v = __ldcg(reinterpret_cast<const uint4*>(yb16 + (size_t)qk[k] * HD) + tid);
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { const float2 f = __bfloat1622float2(h2[i]); s += f.x * f.x + f.y * f.y; }
        ps[k] = s;
      }
#pragma unroll
      for (int k = 0; k < 8; ++k)
        if (qk[k] >= 0) {  // uniform over the CTA (one token)
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) ps[k] += __shfl_xor_sync(0xffffffffu, ps[k], o);
        }
      if (lane == 0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) red[warp * 8 + k] = ps[k];
      }
      CTA_SYNC();
      if (tid < 8) {
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];
        red[NW * 8 + tid] = tsum;
      }
      CTA_SYNC();
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k)
        if (qk[k] >= 0) {
          const float r = wk[k] * rsqrtf(red[NW * 8 + k] * (1.f / HD) + 1e-8f);
          const uint4 v = k < 4 ? yr[k & 3] : __ldcg(reinterpret_cast<const uint4*>(yb16 + (size_t)qk[k] * HD) + tid);
          const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
          for (int i = 0; i < 4; ++i) { const float2 f = __bfloat1622float2(h2[i]); acc[2 * i] += r * f.x; acc[2 * i + 1] += r * f.y; }
        }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      if (fpass) *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();  // red is reused by the next token
    }
#else
""" + old_fin
rep(old_fin, new_fin)
# close the #else after the original per-token loop: its loop ends with 'CTA_SYNC();  // red is reused by the next token\n    }\n#endif'
old_end = """      if (fpass) *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();  // red is reused by the next token
    }
#endif
  }"""
assert src.count(old_end) == 1, src.count(old_end)
src = src.replace(old_end, """      if (fpass) *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();  // red is reused by the next token
    }
#endif  // OKC_FINB16
#endif
  }""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
