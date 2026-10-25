"""sub_v69 = sub_v68 with the moe kernel's in-kernel routing (M <= 32) doing up to 3 tokens per warp at once
(interleaved independent sort / butterfly chains): at M = 32 the 12 warps routed 3 tokens each one after another
(~1.3 us of dependent shuffles per token: routing took 4.35 us of the d32 prologue on H100)."""
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v68.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v69.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)


ROUTEX = r'''
// NT tokens per warp at once (lg0 + j * lgs, j < nv valid; the others computed on zeros and dropped): the NT sort /
// merge chains are independent, so their shuffle latencies overlap.
template <int NT>
__device__ __forceinline__ void warp_route8x(const float* __restrict__ lg0, size_t lgs, int nv, const float* __restrict__ bias,
                                             int lane, int (&e_out)[NT], float (&w_out)[NT]) {
  float sc[NT][8];
  uint32_t k[NT][8];
  float bv[8];
#pragma unroll
  for (int q = 0; q < 8; q++) bv[q] = __ldg(bias + q * 32 + lane);
#pragma unroll
  for (int j = 0; j < NT; j++)
#pragma unroll
    for (int q = 0; q < 8; q++) {
      const float x = j < nv ? __ldcg(lg0 + j * lgs + q * 32 + lane) : 0.f;
      sc[j][q] = __fdividef(1.f, 1.f + __expf(-x * 0.1767766952966369f));
      k[j][q] = (rt_f2ord(sc[j][q] + bv[q]) & 0xFFFFFF00u) | (uint32_t)(255 - (q * 32 + lane));
    }
#pragma unroll
  for (int j = 0; j < NT; j++) {
    RT_CAS(k[j][0], k[j][1]) RT_CAS(k[j][2], k[j][3]) RT_CAS(k[j][4], k[j][5]) RT_CAS(k[j][6], k[j][7])
    RT_CAS(k[j][0], k[j][2]) RT_CAS(k[j][1], k[j][3]) RT_CAS(k[j][4], k[j][6]) RT_CAS(k[j][5], k[j][7])
    RT_CAS(k[j][1], k[j][2]) RT_CAS(k[j][5], k[j][6])
    RT_CAS(k[j][0], k[j][4]) RT_CAS(k[j][1], k[j][5]) RT_CAS(k[j][2], k[j][6]) RT_CAS(k[j][3], k[j][7])
    RT_CAS(k[j][2], k[j][4]) RT_CAS(k[j][3], k[j][5])
    RT_CAS(k[j][1], k[j][2]) RT_CAS(k[j][3], k[j][4]) RT_CAS(k[j][5], k[j][6])
  }
#pragma unroll
  for (int st = 1; st < 32; st <<= 1) {
    uint32_t o[NT][8];
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
      for (int q = 0; q < 8; q++) o[j][q] = __shfl_xor_sync(FULL, k[j][7 - q], st);
#pragma unroll
    for (int j = 0; j < NT; j++) {
#pragma unroll
      for (int q = 0; q < 8; q++) k[j][q] = max(k[j][q], o[j][q]);
      RT_CAS(k[j][0], k[j][4]) RT_CAS(k[j][1], k[j][5]) RT_CAS(k[j][2], k[j][6]) RT_CAS(k[j][3], k[j][7])
      RT_CAS(k[j][0], k[j][2]) RT_CAS(k[j][1], k[j][3]) RT_CAS(k[j][4], k[j][6]) RT_CAS(k[j][5], k[j][7])
      RT_CAS(k[j][0], k[j][1]) RT_CAS(k[j][2], k[j][3]) RT_CAS(k[j][4], k[j][5]) RT_CAS(k[j][6], k[j][7])
    }
  }
#pragma unroll
  for (int j = 0; j < NT; j++) {
    uint32_t mine = k[j][0];
#pragma unroll
    for (int q = 1; q < 8; q++) mine = lane == q ? k[j][q] : mine;
    const int e = 255 - (int)(mine & 0xFFu), owner = e & 31, slot = e >> 5;
    float sv = 0.f;
#pragma unroll
    for (int q = 0; q < 8; q++) {
      const float x = __shfl_sync(FULL, sc[j][q], owner);
      sv = slot == q ? x : sv;
    }
    float tot = lane < 8 ? sv : 0.f;
    tot += __shfl_xor_sync(FULL, tot, 1);
    tot += __shfl_xor_sync(FULL, tot, 2);
    tot += __shfl_xor_sync(FULL, tot, 4);
    e_out[j] = e;
    w_out[j] = __fdividef(sv, tot + 1e-15f);
  }
}
'''
rep("""__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(const Params p, const __grid_constant__ CUtensorMap tm1,""",
    ROUTEX + """
__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(const Params p, const __grid_constant__ CUtensorMap tm1,""")
rep("""    for (int t = warp; t < p.M; t += NTHREADS / 32) {
      int e;
      float w;
      warp_route8(p.logits + (size_t)t * 256, p.rbias, lane, e, w);
      if (lane < TOPK) {
        const int le = e - lstart;
        S.eid[t * TOPK + lane] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
        if (t == (int)blockIdx.x) S.ctopw[lane] = w;  // the combine's weights (M <= 32 < grid: <= one token per CTA)
        S.rtopw[t * TOPK + lane] = w;
        if (blockIdx.x == 0) { p.ids_out[t * TOPK + lane] = e; p.wts_out[t * TOPK + lane] = w; }
      }
    }""", """    // warp w routes tokens w, w + 12, w + 24 together (up to 3 interleaved chains)
    constexpr int NW = NTHREADS / 32;
    auto put = [&](int t, int e, float w) {
      if (t < p.M && lane < TOPK) {
        const int le = e - lstart;
        S.eid[t * TOPK + lane] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
        if (t == (int)blockIdx.x) S.ctopw[lane] = w;  // the combine's weights (M <= 32 < grid: <= one token per CTA)
        S.rtopw[t * TOPK + lane] = w;
        if (blockIdx.x == 0) { p.ids_out[t * TOPK + lane] = e; p.wts_out[t * TOPK + lane] = w; }
      }
    };
    const int nv = warp < p.M ? (p.M - warp + NW - 1) / NW : 0;
    if (nv == 1) {
      int e[1]; float w[1];
      warp_route8x<1>(p.logits + (size_t)warp * 256, (size_t)NW * 256, 1, p.rbias, lane, e, w);
      put(warp, e[0], w[0]);
    } else if (nv == 2) {
      int e[2]; float w[2];
      warp_route8x<2>(p.logits + (size_t)warp * 256, (size_t)NW * 256, 2, p.rbias, lane, e, w);
      put(warp, e[0], w[0]); put(warp + NW, e[1], w[1]);
    } else if (nv >= 3) {
      int e[3]; float w[3];
      warp_route8x<3>(p.logits + (size_t)warp * 256, (size_t)NW * 256, 3, p.rbias, lane, e, w);
      put(warp, e[0], w[0]); put(warp + NW, e[1], w[1]); put(warp + 2 * NW, e[2], w[2]);
    }""")
for a, b in (('"muse_layer_v68"', '"muse_layer_v69"'), ('"muse_layer_v68_attn"', '"muse_layer_v69_attn"'),
             ('"muse_layer_v68_moe"', '"muse_layer_v69_moe"')):
    rep(a, b)
open(OUT, "w").write(s)
print("wrote", OUT)
