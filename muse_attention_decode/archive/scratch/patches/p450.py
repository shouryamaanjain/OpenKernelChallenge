# p450: verify1 full (attn8g3 V1F, K = 15 clusters of 4 per KV head) cross-cluster merge with a ticket (attn8q's E2 pattern):
# each cluster rank takes a relaxed ticket before its receive wait; the non-last ones red.add their merged rows and release a
# second counter; the last one waits for that counter (acquire), adds its own rows from registers (no red.add, no arrive) and
# finalizes. Template flag E2G (attn8g3), runtime bit 55 (python G3_E2). Counter buffer doubled (second half = done counters).
# usage: p450.py SRC DST MODNAME
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:90])
    s = s.replace(old, new)

rep("template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0, bool FX = false, bool PG = false>",
    "template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0, bool FX = false, bool PG = false, bool E2G = false>")
k0 = s.index("attn8g3_kernel(Params p, int chunk) {")
anchor = "  if (!(tid < 128)) cluster_wait();   // consumer 0 waited before its push\n\n  mbar_wait(rxbar, 0);\n"
i = s.index(anchor, k0)
e2 = r"""  if (!(tid < 128)) cluster_wait();   // consumer 0 waited before its push

  if constexpr (E2G) {   // ---- 5'. ticket merge across the head's clusters (C <= 4: one pass, 8 lanes per row)
    int* ctrA = p.counter + (b * Hkvp + hkv) * C + rank;
    int* ctrB = ctrA + p.B * Hkvp * C;
    int ticket = 0;
    if (tid == 0) ticket = atomicAdd(ctrA, 1);
    mbar_wait(rxbar, 0);
    const int d8 = tid & 7, ri = tid >> 3;
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const float* rows = RX + (act ? ri : 0) * PSTR_H1;
    const size_t rstr = (size_t)nmine_max * PSTR_H1;
    float2 ml[4];
    uint4 hv[4];
    #pragma unroll
    for (int u = 0; u < 4; u++) {
      if (u < C) {
        ml[u] = *reinterpret_cast<const float2*>(rows + u * rstr + 32);
        hv[u] = reinterpret_cast<const uint4*>(rows + u * rstr)[d8];
      } else {
        ml[u] = make_float2(-INFINITY, 0.f);
        hv[u] = make_uint4(0, 0, 0, 0);
      }
    }
    const float M = fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x));
    float lsum = 0.f, acc[8];
    #pragma unroll
    for (int e = 0; e < 8; e++) acc[e] = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; u++) {
      const float w = (ml[u].x == -INFINITY) ? 0.f : ml[u].y * ex2(ml[u].x - M);
      lsum += w;
      const uint32_t hw[4] = {hv[u].x, hv[u].y, hv[u].z, hv[u].w};
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hw[e]));
        acc[2 * e] = fmaf(w, f.x, acc[2 * e]);
        acc[2 * e + 1] = fmaf(w, f.y, acc[2 * e + 1]);
      }
    }
    const float sc = (M == -INFINITY) ? 0.f : ex2(M);
    if (tid == 0) s_flag[0] = ticket == Kp - 1;
    __syncthreads();
    float* ga = p.gpart + ((size_t)(b * Hkvp + hkv) * ROWS + row) * PSTR;
    if (s_flag[0] == 0) {
      if (act) {
        red_add_v4(ga + 8 * d8, acc[0] * sc, acc[1] * sc, acc[2] * sc, acc[3] * sc);
        red_add_v4(ga + 8 * d8 + 4, acc[4] * sc, acc[5] * sc, acc[6] * sc, acc[7] * sc);
        if (d8 == 0) red_add_f32(ga + 64, lsum * sc);
      }
      __syncthreads();
      if (tid == 0) red_release_gpu(ctrB, 1);
      return;
    }
    if (tid == 0) {
      while (ld_acquire_gpu(ctrB) < Kp - 1) { }
      *ctrA = 0; *ctrB = 0;
    }
    __syncthreads();
    float o[8], lt = 0.f;
    if (act) {
      const float4 a0 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8)), a1 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8 + 4));
      lt = __ldcg(ga + 64) + lsum * sc;
      o[0] = a0.x + acc[0] * sc; o[1] = a0.y + acc[1] * sc; o[2] = a0.z + acc[2] * sc; o[3] = a0.w + acc[3] * sc;
      o[4] = a1.x + acc[4] * sc; o[5] = a1.y + acc[5] * sc; o[6] = a1.z + acc[6] * sc; o[7] = a1.w + acc[7] * sc;
      reinterpret_cast<float4*>(ga + 8 * d8)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
      reinterpret_cast<float4*>(ga + 8 * d8)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (d8 == 0) ga[64] = 0.f;
    } else {
      #pragma unroll
      for (int e = 0; e < 8; e++) o[e] = 0.f;
    }
    const uint4 gv = act ? *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16) : make_uint4(0, 0, 0, 0);
    finalize_row8s(p, lt, o, vs, gv, tok0 + (row >> 3), hkv * 8 + (row & 7), d8, act);
    return;
  }
  mbar_wait(rxbar, 0);
"""
s = s[:i] + e2 + s[i + len(anchor):]
# launch: verify1 full with bit 55
rep("""(chunk + TILE - 1) / TILE <= 2 * G3S_FULL) k3 = pg ? attn8g3_kernel<true, false, true, 0, false, true> : attn8g3_kernel<true, false, true>;   // verify1 full""",
    """(chunk + TILE - 1) / TILE <= 2 * G3S_FULL) k3 = pg ? attn8g3_kernel<true, false, true, 0, false, true> : (((pt_prefetch >> 55) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, true> : attn8g3_kernel<true, false, true>);   // verify1 full""")
# counters: second half for the done counters
rep("counter = torch.zeros(batch * hkv * C, dtype=torch.int32, device=dev)", "counter = torch.zeros(2 * batch * hkv * C, dtype=torch.int32, device=dev)")
# python flag
rep("Q_RC = 0                 # attn8q full attention", "G3_E2 = False            # verify1 full (attn8g3 V1F): ticket merge across clusters (bit 55)\nQ_RC = 0                 # attn8q full attention")
rep("                  | (1024 if (length == 1 and not cfg[\"window\"] and SHALLOW_L1) else 0)",
    "                  | ((1 << 55) if (G3_E2 and headf and length == 8 and batch == 1) else 0)\n                  | (1024 if (length == 1 and not cfg[\"window\"] and SHALLOW_L1) else 0)")
open(dst, "w").write(s)
print("wrote", dst)
