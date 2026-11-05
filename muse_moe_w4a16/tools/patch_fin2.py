"""Patch the external WGS kernel with OKC_FIN2 (off unless -DOKC_FIN2=1): the final pass handles a CTA's two tokens
(tk, tk + G) together: both tokens' pass-1 row loads, the two CTA-wide reductions and the pass-2 re-reads overlap
(one latency chain instead of two: at bs 256 most CTAs own two tokens and the final pass took 4-8 us locally).
usage: python tools/patch_fin2.py in.py out.py"""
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


rep("#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n", "#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n#ifndef OKC_FIN2\n#define OKC_FIN2 0\n#endif\n")
old = """    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {"""
new = r"""    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
#if OKC_FIN2
    for (int tk0 = blockIdx.x; tk0 < p.M; tk0 += 2 * gridDim.x) {
      const int tkv[2] = {tk0, tk0 + (int)gridDim.x};
      int qv[2][8];
#pragma unroll
      for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) qv[u][sl] = tkv[u] < p.M ? S.pos[tkv[u] * 8 + sl] : -1;
      float ps[2][8];
#pragma unroll
      for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
          ps[u][sl] = 0.f;
          if (qv[u][sl] >= 0) {
            const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[u][sl] * HD) + tid * 2;
            const float4 a = __ldcg(src), b = __ldcg(src + 1);
            ps[u][sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
          }
        }
#pragma unroll
      for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          if (qv[u][sl] >= 0) {  // uniform over the CTA
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ps[u][sl] += __shfl_xor_sync(0xffffffffu, ps[u][sl], o);
          }
      if (lane == 0) {
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int sl = 0; sl < 8; ++sl) red[(u * NW + warp) * 8 + sl] = ps[u][sl];
      }
      CTA_SYNC();
      if (tid < 16) {
        const int u = tid >> 3, sl = tid & 7;
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w) tsum += red[(u * NW + w) * 8 + sl];
        red[2 * NW * 8 + tid] = tsum;
      }
      CTA_SYNC();
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        if (tkv[u] >= p.M) break;  // (uniform)
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          if (qv[u][sl] >= 0) {
            const float r = p.topk_w[tkv[u] * 8 + sl] * rsqrtf(red[2 * NW * 8 + u * 8 + sl] * (1.f / HD) + 1e-8f);
            const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[u][sl] * HD) + tid * 2;
            const float4 a = __ldcg(src), b = __ldcg(src + 1);
            acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
            acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
          }
        uint4 o;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
          ow[i] = *reinterpret_cast<uint32_t*>(&v);
        }
        *reinterpret_cast<uint4*>(p.out + (size_t)tkv[u] * HD + tid * 8) = o;
      }
      CTA_SYNC();  // red is reused by the next pair
    }
#else
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {"""
rep(old, new)
old = """      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();  // red is reused by the next token
    }
  }"""
new = """      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();  // red is reused by the next token
    }
#endif
  }"""
rep(old, new)
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
