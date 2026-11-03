# lean1s VAR 16384 (DEFER): the critical chain first (length -> page-table entries), every other prologue load after them
# (addresses tied to the length by an empty asm), so the cold start's page walks / misses do not queue ahead of the chain.
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
i0 = s.index("__global__ void __launch_bounds__(L1_NT, 1) lean1s_kernel(")
i1 = s.index("}  // namespace", i0)
k = s[i0:i1]
def rep1(a, b):
    global k
    assert k.count(a) == 1, (k.count(a), a[:80])
    k = k.replace(a, b)
rep1("""  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  // thread (g, t): head kh * 8 + g, dims 16c + 2t, +1 (a0) and 16c + 2t + 8, +9 (a2), c = 0..3
  uint32_t qw[4][2];
  {
    const uint32_t* qh = reinterpret_cast<const uint32_t*>(qrow + (kh * 8 + g) * 64);""",
"""  constexpr bool DEFER = (VAR & 16384) != 0;
  const float* ksp = p.k_scale;
  const float* vsp = p.v_scale;
  const float* frp = p.inv_freq;
  const __nv_bfloat16* qrw = qrow;
  const int64_t* clp = p.cache_loc;
  int ent_[2] = {-1, -1};
  if constexpr (DEFER) {   // the critical chain first: length -> entries; the other loads after them, tied to the length
    const int kb_ = P - 2048 + 128 * rank, gk_ = 16 * warp + (lane >> 2);
    #pragma unroll
    for (int i = 0; i < 2; i++) { const int pos = kb_ + gk_ + 8 * i; ent_[i] = pos >= 0 ? __ldg(ptab + pos) : -1; }
    asm volatile("" : "+l"(ksp), "+l"(vsp), "+l"(frp), "+l"(qrw), "+l"(clp) : "r"(P) : "memory");
  }
  const float ks = __ldg(ksp), vs = __ldg(vsp);
  // thread (g, t): head kh * 8 + g, dims 16c + 2t, +1 (a0) and 16c + 2t + 8, +9 (a2), c = 0..3
  uint32_t qw[4][2];
  {
    const uint32_t* qh = reinterpret_cast<const uint32_t*>(qrw + (kh * 8 + g) * 64);""")
rep1("  const float fr = __ldg(p.inv_freq + lane);", "  const float fr = __ldg(frp + lane);")
rep1("    gv = __ldg(reinterpret_cast<const uint4*>(qrow + (p.qkv_stride - 16 * 64) + (kh * 8 + rank) * 64 + lane * 8));",
     "    gv = __ldg(reinterpret_cast<const uint4*>(qrw + (p.qkv_stride - 16 * 64) + (kh * 8 + rank) * 64 + lane * 8));")
rep1("    nv = __ldg(reinterpret_cast<const uint4*>(qrow + 16 * 64 + (l16 >> 3) * 2 * 64 + kh * 64 + (l16 & 7) * 8));\n    cl = __ldg(p.cache_loc + b);",
     "    nv = __ldg(reinterpret_cast<const uint4*>(qrw + 16 * 64 + (l16 >> 3) * 2 * 64 + kh * 64 + (l16 & 7) * 8));\n    cl = __ldg(clp + b);")
rep1("""  for (int i = 0; i < 2; i++) { const int pos = kbase + gk0 + 8 * i; ent[i] = pos >= 0 ? __ldg(ptab + pos) : -1; }
  float sn, cn;   // RoPE at position P, frequency lane (fills the entries' latency)""",
"""  if constexpr (DEFER) { ent[0] = ent_[0]; ent[1] = ent_[1]; }
  else
  for (int i = 0; i < 2; i++) { const int pos = kbase + gk0 + 8 * i; ent[i] = pos >= 0 ? __ldg(ptab + pos) : -1; }
  float sn, cn;   // RoPE at position P, frequency lane (fills the entries' latency)""")
s = s[:i0] + k + s[i1:]
s = s.replace("auto kern = var == 8195 ? lean1s_kernel<8195> :", "auto kern = var == 16387 ? lean1s_kernel<16387> : var == 8195 ? lean1s_kernel<8195> :")
s = s.replace('load_inline("muse_attn_v576"', 'load_inline("muse_attn_dfr"')
open(dst, "w").write(s)
print("wrote", dst)
