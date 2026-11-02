# Upper-bound probe for a register-resident lean8s: VAR bit 1024 skips the f16 K/V tile stores and feeds the
# MMAs from the gathered registers (WRONG numerics, timing only). Writes scratch/l8r/sub_v492ub.py.
src = open("sub_v492.py").read()
def rep(a, b, cnt=1, region=False):
    global src
    if region:   # only inside the lean8s kernel
        i0 = src.index("lean8s_kernel(Params p) {"); i1 = src.index("lean decode1 sliding (q_len 1", i0)
        seg = src[i0:i1]
        assert seg.count(a) == cnt, (a[:80], seg.count(a))
        src = src[:i0] + seg.replace(a, b) + src[i1:]
        return
    assert src.count(a) == cnt, (a[:80], src.count(a))
    src = src.replace(a, b)
rep('muse_attn_v492', 'muse_attn_v492ub', src.count('muse_attn_v492'))
rep("""  // ---- 4. the gathered rows as f16 tiles
  #pragma unroll
  for (int i = 0; i < NI; i++) {
    uint4 c0, c1;
    lv_f16chunks(kr[i], c0, c1);
    *reinterpret_cast<uint4*>(K16 + lv_swz(gk0 + 8 * i, 2 * gc)) = c0;
    *reinterpret_cast<uint4*>(K16 + lv_swz(gk0 + 8 * i, 2 * gc + 1)) = c1;
    lv_f16chunks(vr[i], c0, c1);
    *reinterpret_cast<uint4*>(V16 + lv_swz(gk0 + 8 * i, 2 * gc)) = c0;
    *reinterpret_cast<uint4*>(V16 + lv_swz(gk0 + 8 * i, 2 * gc + 1)) = c1;
  }
  __syncthreads();
""", """  // ---- 4. the gathered rows as f16 tiles
  constexpr bool UB = (VAR & 1024) != 0;
  uint4 kc[2][2], vc[2][2];
  #pragma unroll
  for (int i = 0; i < NI; i++) {
    uint4 c0, c1;
    lv_f16chunks(kr[i], c0, c1);
    kc[i][0] = c0; kc[i][1] = c1;
    if (!UB) {
    *reinterpret_cast<uint4*>(K16 + lv_swz(gk0 + 8 * i, 2 * gc)) = c0;
    *reinterpret_cast<uint4*>(K16 + lv_swz(gk0 + 8 * i, 2 * gc + 1)) = c1;
    }
    lv_f16chunks(vr[i], c0, c1);
    vc[i][0] = c0; vc[i][1] = c1;
    if (!UB) {
    *reinterpret_cast<uint4*>(V16 + lv_swz(gk0 + 8 * i, 2 * gc)) = c0;
    *reinterpret_cast<uint4*>(V16 + lv_swz(gk0 + 8 * i, 2 * gc + 1)) = c1;
    }
  }
  __syncthreads();
""")
rep("""        uint32_t b0, b1, b2, b3;
        lv_ldsm4(K16u + lv_swz(kr0, 2 * c + ((lane >> 3) & 1)), b0, b1, b2, b3);
        const bool hi = (VAR & 1) && c >= 2;""", """        uint32_t b0, b1, b2, b3;
        if (UB) {
          const uint4 kk4 = kc[n2 & 1][c >> 1];
          b0 = (c & 1) ? kk4.y : kk4.x; b1 = (c & 1) ? kk4.x : kk4.y; b2 = (c & 1) ? kk4.w : kk4.z; b3 = (c & 1) ? kk4.z : kk4.w;
        } else {
        lv_ldsm4(K16u + lv_swz(kr0, 2 * c + ((lane >> 3) & 1)), b0, b1, b2, b3);
        }
        const bool hi = (VAR & 1) && c >= 2;""", region=True)
rep("""      uint32_t b0, b1, b2, b3;
      lv_ldsm4t(V16u + lv_swz(vr0, 2 * np + (lane >> 4)), b0, b1, b2, b3);""", """      uint32_t b0, b1, b2, b3;
      if (UB && c2 < 2) {
        const uint4 vv4 = vc[c2 & 1][np >> 1];
        b0 = (np & 1) ? vv4.y : vv4.x; b1 = (np & 1) ? vv4.x : vv4.y; b2 = (np & 1) ? vv4.w : vv4.z; b3 = (np & 1) ? vv4.z : vv4.w;
      } else {
      lv_ldsm4t(V16u + lv_swz(vr0, 2 * np + (lane >> 4)), b0, b1, b2, b3);
      }""", region=True)
rep("auto kern = var == 131 ? lean8s_kernel<131> :", "auto kern = var == 1091 ? lean8s_kernel<1091> : var == 131 ? lean8s_kernel<131> :")
open("scratch/l8r/sub_v492ub.py", "w").write(src)
print("ok")
