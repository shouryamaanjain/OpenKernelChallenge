"""Patch the external WGS kernel with OKC_FINC (off unless -DOKC_FINC=1): the final pass stages a token's active y rows
in shared memory (the ring is idle after the grid barrier) with cp.async -- every thread copies exactly the 32 B it
later reads (its 8 columns of each row), so no CTA barrier is needed for the copies -- and prefetches the CTA's next
token's rows into a second buffer while it reduces and writes the current one. Both passes read shared memory: one
L2 round trip per token instead of two, and the next token's round trip overlaps this one's work (bs > grid: two
tokens per CTA). Route weights load with the rows. Reduction order unchanged (bitwise identical outputs). Tokens with
more than FINC_R active routes fall back to the original global-memory passes.
usage: python tools/patch_finc.py in.py out.py"""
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


rep("#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n", "#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n#ifndef OKC_FINC\n#define OKC_FINC 0\n#endif\n")
old = """#if OKC_FIN2
    for (int tk0 = blockIdx.x; tk0 < p.M; tk0 += 2 * gridDim.x) {"""
new = r"""#if OKC_FINC
    constexpr int FINC_R = 6;  // staged rows per token buffer: 2 x 6 x 16 KB = 192 KB of the idle ring (+ red)
    static_assert(2 * FINC_R * HD * 4 + 1024 <= WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS, "FINC buffers");
    float* ybf = red + 256;
    auto nact = [&](int t) {  // active local routes of token t (uniform over the CTA)
      int c = 0;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) c += S.pos[t * 8 + sl] >= 0;
      return c;
    };
    auto stage = [&](int t, int buf) {  // this thread's 32 B of each active row of token t -> buffer buf
      float* dst = ybf + (size_t)buf * FINC_R * HD + tid * 8;
      int r = 0;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        const int q = S.pos[t * 8 + sl];
        if (q >= 0) {
          const float* s0 = p.ybuf + (size_t)q * HD + tid * 8;
          cp_async16(dst + r * HD, s0, true);
          cp_async16(dst + r * HD + 4, s0 + 4, true);
          ++r;
        }
      }
      cp_commit();
    };
    int tk = blockIdx.x, buf = 0;
    bool cur_st = tk < p.M && nact(tk) <= FINC_R;
    if (cur_st) stage(tk, 0);
    while (tk < p.M) {
      const int tn = tk + (int)gridDim.x;
      const bool nxt_st = tn < p.M && nact(tn) <= FINC_R;
      if (nxt_st) stage(tn, buf ^ 1);  // the next token's rows in flight while this one is reduced
      int qv[8];
      float wv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        qv[sl] = S.pos[tk * 8 + sl];
        wv[sl] = qv[sl] >= 0 ? __ldg(p.topk_w + tk * 8 + sl) : 0.f;
      }
      if (cur_st) {
        if (nxt_st) cp_wait<1>(); else cp_wait<0>();  // this thread's copies of this token (own data: no barrier)
      }
      const float* yrow = ybf + (size_t)buf * FINC_R * HD + tid * 8;
      float ps[8];
      {
        int r = 0;
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
          ps[sl] = 0.f;
          if (qv[sl] >= 0) {
            float4 a, b;
            if (cur_st) {
              a = *reinterpret_cast<const float4*>(yrow + r * HD);
              b = *reinterpret_cast<const float4*>(yrow + r * HD + 4);
            } else {
              const float4* s0 = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
              a = __ldcg(s0); b = __ldcg(s0 + 1);
            }
            ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
            ++r;
          }
        }
      }
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {  // uniform over the CTA (one token)
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
        }
      if (lane == 0) {
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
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
      {
        int r = 0;
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          if (qv[sl] >= 0) {
            const float rr = wv[sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
            float4 a, b;
            if (cur_st) {
              a = *reinterpret_cast<const float4*>(yrow + r * HD);
              b = *reinterpret_cast<const float4*>(yrow + r * HD + 4);
            } else {
              const float4* s0 = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
              a = __ldcg(s0); b = __ldcg(s0 + 1);
            }
            acc[0] += rr * a.x; acc[1] += rr * a.y; acc[2] += rr * a.z; acc[3] += rr * a.w;
            acc[4] += rr * b.x; acc[5] += rr * b.y; acc[6] += rr * b.z; acc[7] += rr * b.w;
            ++r;
          }
      }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();  // red is reused by the next token
      tk = tn;
      buf ^= 1;
      cur_st = nxt_st;
    }
#elif OKC_FIN2
    for (int tk0 = blockIdx.x; tk0 < p.M; tk0 += 2 * gridDim.x) {"""
rep(old, new)
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
