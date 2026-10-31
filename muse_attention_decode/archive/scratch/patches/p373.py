# p373 (lean8s, verify1 sliding): (a) the key-quarter merge stages each warp's O in f16 (64 B per lane instead of 128 B): the
# combining warps read two n-tiles per 16-byte load (8 loads instead of 16); (b) the owners weight the 16 pushed partials with the
# fixed reference (l 2^(m - OFFSET), bounded logits) -- no max pass over the (m, l) pairs before the weighted sum.
import sys, re
src_path, dst_path, mod = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(src_path).read()
a = src.index('__global__ void __launch_bounds__(LV_NT, 1) lean8s_kernel(Params p) {')
b = src.index('}  // namespace', a)
k = src[a:b]
def rep(old, new, cnt=1):
    global k
    n = k.count(old)
    assert n == cnt, (old, n)
    k = k.replace(old, new)
rep('''    float* mr = MRG + ((rg * 4 + kq) * 32 + lane) * 36;
    #pragma unroll
    for (int n = 0; n < 8; n++) *reinterpret_cast<float4*>(mr + 4 * n) = make_float4(o[n][0], o[n][1], o[n][2], o[n][3]);
    *reinterpret_cast<float4*>(mr + 32) = make_float4(mA, mB, lA, lB);''',
'''    float* mr = MRG + ((rg * 4 + kq) * 32 + lane) * 20;   // [16 floats: O as f16, n-tile pairs per 16 B][4: mA, mB, lA, lB]
    #pragma unroll
    for (int n2 = 0; n2 < 4; n2++)
      *reinterpret_cast<uint4*>(mr + 4 * n2) = make_uint4(f16x2(o[2 * n2][0], o[2 * n2][1]), f16x2(o[2 * n2][2], o[2 * n2][3]),
                                                          f16x2(o[2 * n2 + 1][0], o[2 * n2 + 1][1]), f16x2(o[2 * n2 + 1][2], o[2 * n2 + 1][3]));
    *reinterpret_cast<float4*>(mr + 16) = make_float4(mA, mB, lA, lB);''')
rep('''      const float* m0 = MRG + (rg * 4 * 32 + lane) * 36;
      float4 ml[4];
      #pragma unroll
      for (int k = 0; k < 4; k++) ml[k] = *reinterpret_cast<const float4*>(m0 + k * 32 * 36 + 32);''',
'''      const float* m0 = MRG + (rg * 4 * 32 + lane) * 20;
      float4 ml[4];
      #pragma unroll
      for (int k = 0; k < 4; k++) ml[k] = *reinterpret_cast<const float4*>(m0 + k * 32 * 20 + 16);''')
rep('''      uint32_t hA[4], hB[4];
      #pragma unroll
      for (int nn = 0; nn < 4; nn++) {
        float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const float4 v = *reinterpret_cast<const float4*>(m0 + k * 32 * 36 + 4 * (4 * kq + nn));
          a0 = fmaf(v.x, wA[k], a0); a1 = fmaf(v.y, wA[k], a1); b0 = fmaf(v.z, wB[k], b0); b1 = fmaf(v.w, wB[k], b1);
        }
        hA[nn] = f16x2(a0 * iA, a1 * iA);
        hB[nn] = f16x2(b0 * iB, b1 * iB);
      }''',
'''      uint32_t hA[4], hB[4];
      #pragma unroll
      for (int n2 = 0; n2 < 2; n2++) {   // n-tiles 4 kq + 2 n2, + 1 (16 bytes per partial)
        float a[2][2] = {{0.f, 0.f}, {0.f, 0.f}}, bb[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const uint4 v = *reinterpret_cast<const uint4*>(m0 + k * 32 * 20 + 4 * (2 * kq + n2));
          const uint32_t vw[4] = {v.x, v.y, v.z, v.w};
          #pragma unroll
          for (int h2 = 0; h2 < 2; h2++) {
            const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&vw[2 * h2]));
            const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&vw[2 * h2 + 1]));
            a[h2][0] = fmaf(fa.x, wA[k], a[h2][0]); a[h2][1] = fmaf(fa.y, wA[k], a[h2][1]);
            bb[h2][0] = fmaf(fb.x, wB[k], bb[h2][0]); bb[h2][1] = fmaf(fb.y, wB[k], bb[h2][1]);
          }
        }
        #pragma unroll
        for (int h2 = 0; h2 < 2; h2++) {
          hA[2 * n2 + h2] = f16x2(a[h2][0] * iA, a[h2][1] * iA);
          hB[2 * n2 + h2] = f16x2(bb[h2][0] * iB, bb[h2][1] * iB);
        }
      }''')
rep('''    float2 mls[16];
    float M = -INFINITY;
    #pragma unroll
    for (int sidx = 0; sidx < 16; sidx++) { mls[sidx] = RXml[sidx * 2 + lr]; M = fmaxf(M, mls[sidx].x); }
    float a0 = 0.f, a1 = 0.f, ls = 0.f;
    #pragma unroll
    for (int sidx = 0; sidx < 16; sidx++) {
      const float w = mls[sidx].x == -INFINITY ? 0.f : mls[sidx].y * ex2(mls[sidx].x - M);''',
'''    float a0 = 0.f, a1 = 0.f, ls = 0.f;
    #pragma unroll
    for (int sidx = 0; sidx < 16; sidx++) {   // fixed reference: weights l 2^(m - OFFSET) (bounded logits; empty partials have l = 0)
      const float2 ml = RXml[sidx * 2 + lr];
      const float w = ml.y * ex2(ml.x - OFFSET);''')
src = src[:a] + k + src[b:]
m = re.search(r'load_inline\("([^"]+)"', src)
src = src.replace(m.group(0), f'load_inline("{mod}"')
open(dst_path, 'w').write(src)
print("ok")
