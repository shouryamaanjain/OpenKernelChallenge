"""sub_v34 = sub_v33 + MoE startup: as soon as the expert order is known, the helper warp prefetches into L2 this CTA's
estimated first phase-0 A units (uniform split of the static A units), so the DRAM ramp overlaps the cost-balanced
range computation and the producer's cold start."""
import sys
SRC = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/okc-work/muse_decode_layer/sub_v33.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/ubuntu/okc-work/muse_decode_layer/sub_v34.py"
NPF = int(sys.argv[3]) if len(sys.argv) > 3 else 4
s = open(SRC).read()


def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


s = s.replace('"muse_layer_v33_moe"', '"muse_layer_v34_moe"').replace('"muse_layer_v33_attn"', '"muse_layer_v34_attn"').replace('"muse_layer_v33"', '"muse_layer_v34"')
sub1("__device__ __forceinline__ void prefetch_l1(const void* p) {",
     "__device__ __forceinline__ void prefetch_l2_bulk(const void* src, uint32_t bytes) {\n"
     "  asm volatile(\"cp.async.bulk.prefetch.L2.global [%0], %1;\" ::\"l\"(src), \"r\"(bytes) : \"memory\");\n}\n"
     "__device__ __forceinline__ void prefetch_l1(const void* p) {")
sub1("""  if (warp == 0) build_order(S, lane);
  __syncthreads();
""", """  if (warp == 0) build_order(S, lane);
  __syncthreads();
  if (warp == W_HELP && lane < MOE_NPF) {
    // L2 prefetch of this CTA's estimated first phase-0 A units (the uniform split; cost balancing only shifts it)
    const int nA = S.nA[0] - S.dp[0], nAct = S.n_active - S.nwe;
    const int j = (int)((long)blockIdx.x * nA / gridDim.x) + lane;
    if (nA > 0 && j < nA) {
      const int oa = j / NMT1;
      if (oa < nAct) prefetch_l2_bulk(p.w1 + ((size_t)S.order[S.nwe + oa] * NMT1 + (j - oa * NMT1)) * STAGE, STAGE);
    }
  }
""")
sub1("constexpr int NSLOT = 4;", f"constexpr int NSLOT = 4;\nconstexpr int MOE_NPF = {NPF};                 // L2-prefetched A units at kernel start")
open(OUT, "w").write(s)
print("wrote", OUT)
