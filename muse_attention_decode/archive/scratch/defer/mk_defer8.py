# lean8s VAR 16384 (DEFER): as lean1s -- length -> page-table entries first, the other prologue loads after them (tied to the length)
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
i0 = s.index("__global__ void __launch_bounds__((VAR & 4) ? 2 * LV_NT : LV_NT, 1) lean8s_kernel(")
i1 = s.index("__global__ void __launch_bounds__(L1_NT, 1) lean1s_kernel(", i0)
k = s[i0:i1]
def rep1(a, b):
    global k
    assert k.count(a) == 1, (k.count(a), a[:80])
    k = k.replace(a, b)
rep1("""  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  if (PTB) {""", """  constexpr bool DEFER = (VAR & 16384) != 0;
  const float* ksp = p.k_scale;
  const float* vsp = p.v_scale;
  const float* frp = p.inv_freq;
  const __nv_bfloat16* qrw0 = qrow0;
  const int64_t* clp = p.cache_loc;
  int ent_[2] = {-1, -1};
  if constexpr (DEFER) {   // the critical chain first: length -> entries; the other loads after them, tied to the length
    const int kb_ = P - 2048 + 128 * rank, gk_ = KPW * warp + (lane >> 2);
    #pragma unroll
    for (int i = 0; i < NI; i++) { const int pos = kb_ + gk_ + 8 * i; ent_[i] = pos >= 0 ? __ldg(ptab + pos) : -1; }
    asm volatile("" : "+l"(ksp), "+l"(vsp), "+l"(frp), "+l"(qrw0), "+l"(clp) : "r"(P) : "memory");
  }
  const float ks = __ldg(ksp), vs = __ldg(vsp);
  if (PTB) {""")
rep1("  const uint4 qv = (tid < 256) ? __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)qtok * p.qkv_stride",
     "  const uint4 qv = (tid < 256) ? __ldg(reinterpret_cast<const uint4*>(qrw0 + (size_t)qtok * p.qkv_stride")
rep1("  const float fr = __ldg(p.inv_freq + (tid & 31));", "  const float fr = __ldg(frp + (tid & 31));")
rep1("    nv = __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)(tid >> 4) * p.qkv_stride",
     "    nv = __ldg(reinterpret_cast<const uint4*>(qrw0 + (size_t)(tid >> 4) * p.qkv_stride")
rep1("    if (tid < 8) cl = __ldg(p.cache_loc + tok0 + tid);", "    if (tid < 8) cl = __ldg(clp + tok0 + tid);")
rep1("    gv = __ldg(reinterpret_cast<const uint4*>(qrow0 + (size_t)(4 * th + (R >> 3)) * p.qkv_stride",
     "    gv = __ldg(reinterpret_cast<const uint4*>(qrw0 + (size_t)(4 * th + (R >> 3)) * p.qkv_stride")
rep1("""  for (int i = 0; i < NI; i++) { const int pos = kbase + gk0 + 8 * i; ent[i] = pos >= 0 ? __ldg(ptab + pos) : -1; }""",
     """  if constexpr (DEFER) { for (int i = 0; i < NI; i++) ent[i] = ent_[i]; }
  else
  for (int i = 0; i < NI; i++) { const int pos = kbase + gk0 + 8 * i; ent[i] = pos >= 0 ? __ldg(ptab + pos) : -1; }""")
s = s[:i0] + k + s[i1:]
s = s.replace("auto kern = var == 2115 ? lean8s_kernel<2115> :", "auto kern = var == 16451 ? lean8s_kernel<16451> : var == 2115 ? lean8s_kernel<2115> :")
open(dst, "w").write(s)
print("wrote", dst)
