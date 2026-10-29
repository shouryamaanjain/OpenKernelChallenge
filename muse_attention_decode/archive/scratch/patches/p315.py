# v315 = base + attn8q push with 16-byte st.async (thread pairs trade 8-byte halves, as attn8g3) instead of 8-byte
# stores: half the DSMEM transactions of the partial push (H200 probe19: the push took ~1.0 us of the verify16/32 full
# tail). 16-byte destinations need aligned rows: the receive buffer splits into dims [2C][nmine_max][32 floats] and
# (m, l) [2C][nmine_max][2] (same size as the 34-float rows).
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
a = s.index("template <int CREG>   // consumer registers after setmaxnreg")
z = s.index("// ---------------------------------------------------------------- q_len 8, one KV head per CTA", a)
k = s[a:z]
def rep(old, new):
    global k
    assert k.count(old) == 1, (k.count(old), old[:100])
    k = k.replace(old, new)
rep("""      const uint32_t dst = map_rank(rx_base + (((rank * 2 + par) * nmine_max + ri) * PSTR_H) * 4, d);
      const uint32_t bar = map_rank(rxbar, d);
      #pragma unroll
      for (int mm = 0; mm < 4; mm++) {
        const __half2 a01 = __floats2half2_rn(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
        const __half2 a23 = __floats2half2_rn(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
        st_async_v2(dst + (16 * mm + 4 * t) * 2, __uint_as_float(*reinterpret_cast<const uint32_t*>(&a01)), __uint_as_float(*reinterpret_cast<const uint32_t*>(&a23)), bar);
      }
      if (t == 0) st_async_v2(dst + 32 * 4, R[hf] * 0.125f, lt, bar);""",
"""      const int slot = (rank * 2 + par) * nmine_max + ri;
      const uint32_t dst = map_rank(rx_base + slot * 128, d);                                // dims (128 B rows)
      const uint32_t dml = map_rank(rx_base + (2 * C * nmine_max * 32 + slot * 2) * 4, d);   // (m, l)
      const uint32_t bar = map_rank(rxbar, d);
      // dims 16mm + 4t..+3 are 8 bytes at 32mm + 8t: thread pairs (2p, 2p + 1) trade halves so that each stores 16 bytes
      // (the even thread chunk mm = 2k, the odd one mm = 2k + 1, at 32mm + 16p)
      uint32_t x[4][2];
      #pragma unroll
      for (int mm = 0; mm < 4; mm++) {
        const __half2 a01 = __floats2half2_rn(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
        const __half2 a23 = __floats2half2_rn(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
        x[mm][0] = *reinterpret_cast<const uint32_t*>(&a01);
        x[mm][1] = *reinterpret_cast<const uint32_t*>(&a23);
      }
      const bool odd = t & 1;
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const uint32_t g0 = odd ? x[2 * kk][0] : x[2 * kk + 1][0], g1 = odd ? x[2 * kk][1] : x[2 * kk + 1][1];
        const uint32_t y0 = __shfl_xor_sync(0xffffffffu, g0, 1), y1 = __shfl_xor_sync(0xffffffffu, g1, 1);
        const uint32_t k0 = odd ? x[2 * kk + 1][0] : x[2 * kk][0], k1 = odd ? x[2 * kk + 1][1] : x[2 * kk][1];
        const uint4 v = odd ? make_uint4(y0, y1, k0, k1) : make_uint4(k0, k1, y0, y1);
        st_async_v4u(dst + (16 * (2 * kk + (odd ? 1 : 0)) + 8 * (t >> 1)) * 2, v, bar);
      }
      if (t == 0) st_async_v2(dml, R[hf] * 0.125f, lt, bar);""")
rep("""    const Part4 a = merge_rows_h(RX + (act ? ri : 0) * PSTR_H, (size_t)nmine_max * PSTR_H, 2 * C, d4);""",
"""    const Part4 a = merge_rows_h2(RX + (act ? ri : 0) * 32, RX + 2 * C * nmine_max * 32 + (act ? ri : 0) * 2, nmine_max, 2 * C, d4);""")
s = s[:a] + k + s[z:]
# merge_rows_h over the split layout
m0 = s.index("DEVI Part4 merge_rows_h(const float* rows, size_t stride, int n, int d4) {")
s = s[:m0] + """// merge_rows_h for a split receive buffer: dims rows [k][32 floats] and (m, l) pairs [k][2] (contribution stride ks rows)
DEVI Part4 merge_rows_h2(const float* dims, const float* ml2, int ks, int n, int d4) {
  float M = -INFINITY;
  #pragma unroll 4
  for (int k = 0; k < n; k++) M = fmaxf(M, ml2[k * ks * 2]);
  Part4 a = {M, 0.f, make_float4(0.f, 0.f, 0.f, 0.f)};
  if (M == -INFINITY) return a;
  #pragma unroll 4
  for (int k = 0; k < n; k++) {
    const float2 ml = *reinterpret_cast<const float2*>(ml2 + k * ks * 2);
    const float w = (ml.x == -INFINITY) ? 0.f : ml.y * ex2(ml.x - M);
    const uint2 hv = reinterpret_cast<const uint2*>(dims + k * ks * 32)[d4];
    const float2 o01 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
    const float2 o23 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
    a.l += w;
    a.o.x = fmaf(w, o01.x, a.o.x); a.o.y = fmaf(w, o01.y, a.o.y);
    a.o.z = fmaf(w, o23.x, a.o.z); a.o.w = fmaf(w, o23.y, a.o.w);
  }
  return a;
}
""" + s[m0:]
# st_async_v4u is defined after attn8q: move its definition ahead of the kernel
d0 = s.index("DEVI void st_async_v4u(uint32_t raddr, uint4 v, uint32_t rbar) {")
d1 = s.index("\n}\n", d0) + 3
defn = s[d0:d1]
s = s[:d0] + s[d1:]
q0 = s.index("template <int CREG>   // consumer registers after setmaxnreg")
s = s[:q0] + defn + s[q0:]
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
