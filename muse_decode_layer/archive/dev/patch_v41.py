"""sub_v41 = sub_v37 + boundary1/2 for 2 < T <= 8 + MoE startup for T <= 32: the moe kernel routes in-kernel from the
router logits (written two kernels back, so complete at launch) BEFORE its PDL wait, builds its schedule and lets the
producer stream expert weights while moeprep (now norm-only) runs; it also writes the ids / weights outputs. Only the
consumers and the loader (they read pn) wait for moeprep."""
import sys
SRC = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/okc-work/muse_decode_layer/sub_v37.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/ubuntu/okc-work/muse_decode_layer/sub_v41.py"
s = open(SRC).read()


def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


for a in ("", "_attn", "_moe", "_moetr", "_moetr2"):
    s = s.replace(f'"muse_layer_v37{a}"', f'"muse_layer_v41{a}"')
# ---- moe kernel: params
sub1("  const int* ls_ptr;          // device local_start (layer input)\n",
     "  const int* ls_ptr;          // device local_start (layer input)\n"
     "  const float* logits;        // rik: router logits [M, 256] (fp32, hi + lo summed)\n"
     "  const float* rbias;         // rik: router bias [256]\n"
     "  int* ids_out;               // rik: top-8 expert ids [M, 8] (output)\n"
     "  float* wts_out;             // rik: routing weights [M, 8] (output)\n"
     "  int rik;                    // route in-kernel (M <= 32)\n")
ROUTE = r'''
// One warp: top-8 of sigmoid(logit * m) + bias for one token (identical to the layer's moeprep routing): keys =
// order-preserving score bits (low 8 dropped) | 255 - e, per-lane sorting network + bitonic butterfly merge.
// Lane r < 8 gets pick r: (expert, score / sum of the 8 scores).
#define RT_CAS(a, b) { const uint32_t hi_ = max(a, b), lo_ = min(a, b); a = hi_; b = lo_; }
__device__ __forceinline__ uint32_t rt_f2ord(float f) { uint32_t u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__device__ __forceinline__ void warp_route8(const float* __restrict__ lg, const float* __restrict__ bias, int lane, int& e_out, float& w_out) {
  float sc[8];
  uint32_t k0, k1, k2, k3, k4, k5, k6, k7;
#pragma unroll
  for (int k = 0; k < 8; k++) sc[k] = __fdividef(1.f, 1.f + __expf(-__ldcg(lg + k * 32 + lane) * 0.1767766952966369f));
  k0 = (rt_f2ord(sc[0] + __ldg(bias + 0 * 32 + lane)) & 0xFFFFFF00u) | (uint32_t)(255 - (0 * 32 + lane));
  k1 = (rt_f2ord(sc[1] + __ldg(bias + 1 * 32 + lane)) & 0xFFFFFF00u) | (uint32_t)(255 - (1 * 32 + lane));
  k2 = (rt_f2ord(sc[2] + __ldg(bias + 2 * 32 + lane)) & 0xFFFFFF00u) | (uint32_t)(255 - (2 * 32 + lane));
  k3 = (rt_f2ord(sc[3] + __ldg(bias + 3 * 32 + lane)) & 0xFFFFFF00u) | (uint32_t)(255 - (3 * 32 + lane));
  k4 = (rt_f2ord(sc[4] + __ldg(bias + 4 * 32 + lane)) & 0xFFFFFF00u) | (uint32_t)(255 - (4 * 32 + lane));
  k5 = (rt_f2ord(sc[5] + __ldg(bias + 5 * 32 + lane)) & 0xFFFFFF00u) | (uint32_t)(255 - (5 * 32 + lane));
  k6 = (rt_f2ord(sc[6] + __ldg(bias + 6 * 32 + lane)) & 0xFFFFFF00u) | (uint32_t)(255 - (6 * 32 + lane));
  k7 = (rt_f2ord(sc[7] + __ldg(bias + 7 * 32 + lane)) & 0xFFFFFF00u) | (uint32_t)(255 - (7 * 32 + lane));
  RT_CAS(k0, k1) RT_CAS(k2, k3) RT_CAS(k4, k5) RT_CAS(k6, k7)
  RT_CAS(k0, k2) RT_CAS(k1, k3) RT_CAS(k4, k6) RT_CAS(k5, k7)
  RT_CAS(k1, k2) RT_CAS(k5, k6)
  RT_CAS(k0, k4) RT_CAS(k1, k5) RT_CAS(k2, k6) RT_CAS(k3, k7)
  RT_CAS(k2, k4) RT_CAS(k3, k5)
  RT_CAS(k1, k2) RT_CAS(k3, k4) RT_CAS(k5, k6)
#pragma unroll
  for (int s = 1; s < 32; s <<= 1) {
    const uint32_t o0 = __shfl_xor_sync(FULL, k7, s), o1 = __shfl_xor_sync(FULL, k6, s);
    const uint32_t o2 = __shfl_xor_sync(FULL, k5, s), o3 = __shfl_xor_sync(FULL, k4, s);
    const uint32_t o4 = __shfl_xor_sync(FULL, k3, s), o5 = __shfl_xor_sync(FULL, k2, s);
    const uint32_t o6 = __shfl_xor_sync(FULL, k1, s), o7 = __shfl_xor_sync(FULL, k0, s);
    k0 = max(k0, o0); k1 = max(k1, o1); k2 = max(k2, o2); k3 = max(k3, o3);
    k4 = max(k4, o4); k5 = max(k5, o5); k6 = max(k6, o6); k7 = max(k7, o7);
    RT_CAS(k0, k4) RT_CAS(k1, k5) RT_CAS(k2, k6) RT_CAS(k3, k7)
    RT_CAS(k0, k2) RT_CAS(k1, k3) RT_CAS(k4, k6) RT_CAS(k5, k7)
    RT_CAS(k0, k1) RT_CAS(k2, k3) RT_CAS(k4, k5) RT_CAS(k6, k7)
  }
  uint32_t mine = k0;
  mine = lane == 1 ? k1 : mine; mine = lane == 2 ? k2 : mine; mine = lane == 3 ? k3 : mine;
  mine = lane == 4 ? k4 : mine; mine = lane == 5 ? k5 : mine; mine = lane == 6 ? k6 : mine;
  mine = lane == 7 ? k7 : mine;
  const int e = 255 - (int)(mine & 0xFFu), owner = e & 31, slot = e >> 5;
  float sv = 0.f;
#pragma unroll
  for (int k = 0; k < 8; k++) {
    const float x = __shfl_sync(FULL, sc[k], owner);
    sv = slot == k ? x : sv;
  }
  float tot = lane < 8 ? sv : 0.f;
  tot += __shfl_xor_sync(FULL, tot, 1);
  tot += __shfl_xor_sync(FULL, tot, 2);
  tot += __shfl_xor_sync(FULL, tot, 4);
  e_out = e;
  w_out = __fdividef(sv, tot + 1e-15f);
}
'''
sub1("__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(const Params p) {", ROUTE + "\n__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(const Params p) {")
sub1("""  // PDL: everything below reads the previous kernel's outputs (pn, ids, wts)
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int lstart = __ldg(p.ls_ptr);
  const int npairs = p.M * TOPK;
  // routing ids -> shared memory once (all loads in flight together), then counts with one shared atomic per
  // distinct expert per 32 ids (hot experts would serialize otherwise)
#pragma unroll 4
  for (int i = tid; i < npairs; i += NTHREADS) {
    const int le = __ldg(p.ids + i) - lstart;
    S.eid[i] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
  }
  __syncthreads();""", """  const int lstart = __ldg(p.ls_ptr);
  const int npairs = p.M * TOPK;
  if (p.rik) {
    // M <= 32: route here, before the PDL wait (the logits were written two kernels back); CTA 0 writes the outputs
    for (int t = warp; t < p.M; t += NTHREADS / 32) {
      int e;
      float w;
      warp_route8(p.logits + (size_t)t * 256, p.rbias, lane, e, w);
      if (lane < TOPK) {
        const int le = e - lstart;
        S.eid[t * TOPK + lane] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
        if (t == (int)blockIdx.x) S.ctopw[lane] = w;  // the combine's weights (M <= 32 < grid: <= one token per CTA)
        if (blockIdx.x == 0) { p.ids_out[t * TOPK + lane] = e; p.wts_out[t * TOPK + lane] = w; }
      }
    }
  } else {
    // PDL: the routing ids come from the previous kernel
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // routing ids -> shared memory once (all loads in flight together), then counts with one shared atomic per
    // distinct expert per 32 ids (hot experts would serialize otherwise)
#pragma unroll 4
    for (int i = tid; i < npairs; i += NTHREADS) {
      const int le = __ldg(p.ids + i) - lstart;
      S.eid[i] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __syncthreads();""")
# trace slot 8 moved if present
s = s.replace("""  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __syncthreads();
  if (tid == 0) TRACE(8);""", """  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __syncthreads();""")
# loader: wait for pn in rik mode
sub1("""    } else {
      loader(p, S, descs, ring_s, bars_s, lane);
    }""", """    } else {
      if (p.rik) asm volatile("griddepcontrol.wait;" ::: "memory");  // B rows come from pn (previous kernel)
      loader(p, S, descs, ring_s, bars_s, lane);
    }""")
sub1("""    build_pairs(S, p, warp, lane);
    for (int i = threadIdx.x; i < 8 * TOPK; i += NCW * 32) {  // preload: the combine runs from a cold L2
      const int t = blockIdx.x + (i / TOPK) * gridDim.x;
      if (t < p.M) S.ctopw[i] = __ldg(p.topw + t * TOPK + i % TOPK);
    }""", """    build_pairs(S, p, warp, lane);
    if (p.rik) {
      asm volatile("griddepcontrol.wait;" ::: "memory");  // pn comes from the previous kernel
      if (tid == 0) TRACE(8);
    } else {
      for (int i = threadIdx.x; i < 8 * TOPK; i += NCW * 32) {  // preload: the combine runs from a cold L2
        const int t = blockIdx.x + (i / TOPK) * gridDim.x;
        if (t < p.M) S.ctopw[i] = __ldg(p.topw + t * TOPK + i % TOPK);
      }
    }""")
# host: moe_forward signature gains logits, rbias, rik
sub1("""                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, int64_t grid, int64_t rr) {
  Params p;""", """                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, int64_t grid, int64_t rr,
                 torch::Tensor logits, torch::Tensor rbias, int64_t rik) {
  Params p;
  p.logits = logits.data_ptr<float>();
  p.rbias = rbias.data_ptr<float>();
  p.ids_out = ids.data_ptr<int>();
  p.wts_out = topw.data_ptr<float>();
  p.rik = (int)rik;""")
sub1("""                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, int64_t grid, int64_t rr);""",
     """                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, int64_t grid, int64_t rr,
                 torch::Tensor logits, torch::Tensor rbias, int64_t rik);""")
# ---- moeprep: optional routing CTAs
sub1("""void moeprep(torch::Tensor p, int64_t ldp, torch::Tensor logits, int64_t ldl, int64_t lo_off, torch::Tensor bias,
             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T) {
    launch_pdl(moeprep_kernel, dim3(T + (T + 15) / 16),""", """void moeprep(torch::Tensor p, int64_t ldp, torch::Tensor logits, int64_t ldl, int64_t lo_off, torch::Tensor bias,
             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route) {
    launch_pdl(moeprep_kernel, dim3(T + (route ? (T + 15) / 16 : 0)),""")
sub1("""             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T);""",
     """             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route);""")
# ---- python kernel_fn
sub1("""        ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T)
    else:
        ldp = D_EXPERT + 2 * N_EXPERTS
        ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T)
    _moe_mod().moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                           st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mgrid"], 1)""",
"""        # routing happens inside the moe kernel (before its PDL wait); moeprep only normalizes
        ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 0)
        _moe_mod().moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mgrid"], 1,
                               logits, st["router_bias"], 1)
    else:
        ldp = D_EXPERT + 2 * N_EXPERTS
        ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1)
        _moe_mod().moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mgrid"], 1,
                               pr, st["router_bias"], 0)""")
# boundary_mc only for T <= 2
sub1("    if T <= 8:\n        ext.boundary_mc(a, a,", "    if T <= 2:\n        ext.boundary_mc(a, a,")
sub1("    if T <= 8:\n        ext.boundary_mc(f, st[\"g_postffn\"],", "    if T <= 2:\n        ext.boundary_mc(f, st[\"g_postffn\"],")
open(OUT, "w").write(s)
print("wrote", OUT)
