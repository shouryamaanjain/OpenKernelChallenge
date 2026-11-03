# lean1s / lean8s VAR 131072 (TLBF): the K / V pool TLB warm-up actually issued at entry. ptxas sank the old tlb_warm loads /
# prefetches behind the wait on the length (SASS: CCTL after the entries), so they never ran ahead of the critical chain.
# Here one real 4-byte load per 2 MB page (threads 0 .. 2 npg - 1) feeds the length's first use in those threads (an
# unfoldable test), so ptxas must issue it first; its page walk then overlaps the length load.
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep1(kk, a, b):
    assert kk.count(a) == 1, (kk.count(a), a[:80])
    return kk.replace(a, b)
WARM = """  uint32_t wv_ = 0;
  if constexpr ((VAR & 131072) != 0) {   // TLBF: one real load per 2 MB page of the K and V pools, ahead of the length's use
    const size_t bytes_ = (size_t)NB_ * p.max_pages * HKV_ * 64;
    const int npg_ = (int)((bytes_ + (2u << 20) - 1) >> 21);
    if (tid < 2 * npg_) {
      const uint8_t* a_ = ((tid & 1) ? p.v_cache : p.k_cache) + ((size_t)(tid >> 1) << 21);
      asm volatile("ld.global.nc.u32 %0, [%1];\\n" : "=r"(wv_) : "l"(a_));
    }
  }
"""
# ---- lean1s (B = 1 unless VAR 8192; 2 KV heads)
i0 = s.index("__global__ void __launch_bounds__(L1_NT, 1) lean1s_kernel(")
i1 = s.index("}  // namespace", i0)
k = s[i0:i1]
k = rep1(k, "  const int P = __ldg(p.seq_lens + b);\n", "  const int P = __ldg(p.seq_lens + b);\n" + WARM.replace("NB_", "((VAR & 8192) ? p.B : 1)").replace("HKV_", "2"))
k = rep1(k, """  // ---- 2. keys: lane -> (slot 16w + 8i + (lane >> 2), 16-byte chunk lane & 3 of the KV head's 64-byte half row), i = 0, 1
  const int kbase = P - 2048 + 128 * rank;""",
"""  int Pk = P;
  if constexpr ((VAR & 131072) != 0) Pk += (wv_ == 0x7f7f7f7fu && P == -0x7f7f7f7f) ? 1 : 0;   // never true; not foldable
  // ---- 2. keys: lane -> (slot 16w + 8i + (lane >> 2), 16-byte chunk lane & 3 of the KV head's 64-byte half row), i = 0, 1
  const int kbase = Pk - 2048 + 128 * rank;""")
s = s[:i0] + k + s[i1:]
# ---- lean8s (B requests, p.Hkv KV heads)
i0 = s.index("__global__ void __launch_bounds__((VAR & 4) ? 2 * LV_NT : LV_NT, 1) lean8s_kernel(")
i1 = s.index("__global__ void __launch_bounds__(L1_NT, 1) lean1s_kernel(", i0)
k = s[i0:i1]
k = rep1(k, "  const int P = __ldg(p.seq_lens + b);\n", "  const int P = __ldg(p.seq_lens + b);\n" + WARM.replace("NB_", "1").replace("HKV_", "p.Hkv"))
k = rep1(k, """  // ---- 2. keys: warp w gathers key slots 16w..16w+15, lane -> (slot 16w + 8i + (lane >> 2), 16-byte chunk lane & 3), i = 0, 1
  const int kbase = P - 2048 + 128 * rank;                        // position of key slot 0 (P - 2048 is in no token's window)""",
"""  int Pk = P;
  if constexpr ((VAR & 131072) != 0) Pk += (wv_ == 0x7f7f7f7fu && P == -0x7f7f7f7f) ? 1 : 0;   // never true; not foldable
  // ---- 2. keys: warp w gathers key slots 16w..16w+15, lane -> (slot 16w + 8i + (lane >> 2), 16-byte chunk lane & 3), i = 0, 1
  const int kbase = Pk - 2048 + 128 * rank;                        // position of key slot 0 (P - 2048 is in no token's window)""")
s = s[:i0] + k + s[i1:]
s = s.replace("auto kern = var == 8195 ? lean1s_kernel<8195> :", "auto kern = var == 131075 ? lean1s_kernel<131075> : var == 8195 ? lean1s_kernel<8195> :")
s = s.replace("auto kern = var == 2115 ? lean8s_kernel<2115> :", "auto kern = var == 131139 ? lean8s_kernel<131139> : var == 2115 ? lean8s_kernel<2115> :")
s = s.replace('load_inline("muse_attn_v576"', 'load_inline("muse_attn_tlbf"')
open(dst, "w").write(s)
print("wrote", dst)
