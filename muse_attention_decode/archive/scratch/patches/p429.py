# p429: attn8q epilogue E2 (K > 1): (1) owner merge in one pass, 8 lanes x 8 dims per row, inactive rows skip it;
# (2) a relaxed ticket (counter A) taken while the cluster pushes land decides the request's last cluster rank;
# (3) the other clusters red.add (sum w O, sum w l) 2^M and release-increment counter B (fire and forget); the last
# one waits for B, reads the (fully applied) accumulators, adds its own merged rows from registers and finalizes.
# Its own red.adds never sit in front of its read-back. usage: p429.py SRC DST MODNAME
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:120])
    s = s.replace(a, b)
# helpers: an 8-lane merge and acquire/release counter ops
rep("DEVI Part4 merge_rows_h(const float* rows, size_t stride, int n, int d4) {",
"""// merge_rows_h2 with 8 lanes per row (8 dims at 8*d8): M, the summed weights L and the weighted dims o[8]
DEVI void merge_rows_h8(const float* dims, const float* ml2, int ks, int n, int d8, float& M, float& L, float (&o)[8]) {
  M = -INFINITY; L = 0.f;
  #pragma unroll
  for (int e = 0; e < 8; e++) o[e] = 0.f;
  #pragma unroll 4
  for (int k = 0; k < n; k++) M = fmaxf(M, ml2[k * ks * 2]);
  if (M == -INFINITY) return;
  #pragma unroll 4
  for (int k = 0; k < n; k++) {
    const float2 ml = *reinterpret_cast<const float2*>(ml2 + k * ks * 2);
    const float w = (ml.x == -INFINITY) ? 0.f : ml.y * ex2(ml.x - M);
    const uint4 hv = reinterpret_cast<const uint4*>(dims + k * ks * 32)[d8];
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&hv.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
    const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&hv.z)), d = __half22float2(*reinterpret_cast<const __half2*>(&hv.w));
    L += w;
    o[0] = fmaf(w, a.x, o[0]); o[1] = fmaf(w, a.y, o[1]); o[2] = fmaf(w, b.x, o[2]); o[3] = fmaf(w, b.y, o[3]);
    o[4] = fmaf(w, c.x, o[4]); o[5] = fmaf(w, c.y, o[5]); o[6] = fmaf(w, d.x, o[6]); o[7] = fmaf(w, d.y, o[7]);
  }
}
DEVI int ld_acquire_gpu(const int* a) { int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(v) : "l"(a) : "memory"); return v; }
DEVI void red_release_gpu(int* a, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" :: "l"(a), "r"(v) : "memory"); }
DEVI Part4 merge_rows_h(const float* rows, size_t stride, int n, int d4) {""")
rep("template <int CREG, int CC = 0>   // consumer registers after setmaxnreg (gatherers drop to 40); CC: compile-time cluster size\n__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {",
    "template <int CREG, int CC = 0, int E2 = 0>   // consumer registers after setmaxnreg (gatherers drop to 40); CC: compile-time cluster size; E2: epilogue 2\n__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {")
old5 = """  // ---- 5. merge this CTA's rows; K > 1: then across the request's clusters
  mbar_wait(rxbar, 0);
  const int d4 = tid & 15;
"""
new5 = """  if (E2 && p.K > 1) {   // ---- 5'. one-pass merge; ticket; the non-last clusters red.add, the last one adds its rows locally
    int* ctrA = p.counter + (b * p.ngrp + grp) * C + rank;
    int* ctrB = ctrA + p.B * p.ngrp * C;
    int ticket = 0;
    if (tid == 0) ticket = atomicAdd(ctrA, 1);
    mbar_wait(rxbar, 0);
    const int d8 = tid & 7;
    float M = -INFINITY, Lw = 0.f, om[8];
    #pragma unroll
    for (int e = 0; e < 8; e++) om[e] = 0.f;
    const int ri0 = tid >> 3;   // NTQ / 8 = 80 rows per pass >= nmine for C >= 2
    const bool act0 = ri0 < nmine;
    if (act0) merge_rows_h8(RX + ri0 * 32, RX + 2 * C * nmine_max * 32 + ri0 * 2, nmine_max, 2 * C, d8, M, Lw, om);
    const float sc = (M == -INFINITY) ? 0.f : ex2(M);
    if (tid == 0) s_flag[0] = ticket == p.K - 1;
    __syncthreads();
    const int row0 = rank + C * (act0 ? ri0 : 0);
    float* ga0 = p.gpart + ((size_t)(b * p.ngrp + grp) * p.K * ROWS + row0) * PSTR;   // slot 0; slot k at + k * ROWS * PSTR
    const int kcs = kc;
    if (s_flag[0] == 0) {
      if (act0) {   // plain stores into this cluster's slot (no L2 read-modify-write)
        float* gs0 = ga0 + (size_t)kcs * ROWS * PSTR;
        reinterpret_cast<float4*>(gs0 + 8 * d8)[0] = make_float4(om[0] * sc, om[1] * sc, om[2] * sc, om[3] * sc);
        reinterpret_cast<float4*>(gs0 + 8 * d8)[1] = make_float4(om[4] * sc, om[5] * sc, om[6] * sc, om[7] * sc);
        if (d8 == 0) gs0[64] = Lw * sc;
      }
      __syncthreads();
      if (tid == 0) red_release_gpu(ctrB, 1);
      return;
    }
    if (tid == 0) {
      while (ld_acquire_gpu(ctrB) < p.K - 1) { }
      *ctrA = 0; *ctrB = 0;
    }
    __syncthreads();
    float o[8], lt = 0.f;
    if (act0) {   // the other clusters' slots (all loads in flight), then this cluster's rows from registers
      lt = Lw * sc;
      #pragma unroll
      for (int e = 0; e < 8; e++) o[e] = om[e] * sc;
      #pragma unroll 1
      for (int k0 = 0; k0 < p.K; k0 += 4) {
        float4 a0[4], a1[4]; float al[4];
        #pragma unroll
        for (int u = 0; u < 4; u++) {
          const int k = k0 + u;
          const bool use = k < p.K && k != kcs;
          const float* gk = ga0 + (size_t)(use ? k : 0) * ROWS * PSTR;
          a0[u] = use ? __ldcg(reinterpret_cast<const float4*>(gk + 8 * d8)) : make_float4(0.f, 0.f, 0.f, 0.f);
          a1[u] = use ? __ldcg(reinterpret_cast<const float4*>(gk + 8 * d8 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
          al[u] = use ? __ldcg(gk + 64) : 0.f;
        }
        #pragma unroll
        for (int u = 0; u < 4; u++) {
          o[0] += a0[u].x; o[1] += a0[u].y; o[2] += a0[u].z; o[3] += a0[u].w;
          o[4] += a1[u].x; o[5] += a1[u].y; o[6] += a1[u].z; o[7] += a1[u].w; lt += al[u];
        }
      }
    } else {
      #pragma unroll
      for (int e = 0; e < 8; e++) o[e] = 0.f;
    }
    const uint4 gv = act0 ? *reinterpret_cast<const uint4*>(gs + ri0 * 128 + d8 * 16) : make_uint4(0, 0, 0, 0);
    finalize_row8(p, lt, o, vs, gv, tok0 + (row0 >> 4), grp * 16 + (row0 & 15), d8, act0);
    return;
  }
  // ---- 5. merge this CTA's rows; K > 1: then across the request's clusters
  mbar_wait(rxbar, 0);
  const int d4 = tid & 15;
"""
# only inside attn8q: the first occurrence after the attn8q kernel start
k0 = s.index("__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {")
k1 = s.index(old5, k0)
s = s[:k1] + new5 + s[k1 + len(old5):]
rep("      auto kq = (pt_prefetch & 131072) ? attn8q_kernel<112> : attn8q_kernel<104>;   // (a compile-time C = 2 instance runs slower)\n",
    "      auto kq = ((pt_prefetch >> 41) & 1) ? ((pt_prefetch & 131072) ? attn8q_kernel<112, 0, 1> : attn8q_kernel<104, 0, 1>)\n"
    "                                          : ((pt_prefetch & 131072) ? attn8q_kernel<112> : attn8q_kernel<104>);   // (a compile-time C = 2 instance runs slower)\n")
rep("Q_CREG = 104             # attn8q consumer registers (104 or 112)\n",
    "Q_CREG = 104             # attn8q consumer registers (104 or 112)\nQ_E2 = True              # attn8q epilogue 3 (one-pass merge, ticket, per-cluster slots stored, last cluster sums them)\n")
rep("                  | ((65536 | (131072 if Q_CREG == 112 else 0) if ATTN8Q else 32768) if (length == 8 and not cfg[\"window\"] and batch in SPLITPROD_BATCHES) else 0)\n",
    "                  | ((65536 | (131072 if Q_CREG == 112 else 0) | ((1 << 41) if Q_E2 else 0) if ATTN8Q else 32768) if (length == 8 and not cfg[\"window\"] and batch in SPLITPROD_BATCHES) else 0)\n")
open(dst, "w").write(s)
print("wrote", dst)
