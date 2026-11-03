# lean1s / lean8s VAR 65536 (HOIST): every prologue load issued at entry, before the length's first use. ptxas otherwise sinks the
# query / gate / new-row loads behind the wait on the length, onto the page-table entries' scoreboard, so the K/V gathers wait for
# them too. The length's first use is made to depend on all their values (an unfoldable test), so they must issue first.
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
# ---- lean1s
i0 = s.index("__global__ void __launch_bounds__(L1_NT, 1) lean1s_kernel(")
i1 = s.index("}  // namespace", i0)
k = s[i0:i1]
def rep1(kk, a, b):
    assert kk.count(a) == 1, (kk.count(a), a[:80])
    return kk.replace(a, b)
k = rep1(k, """  // ---- 2. keys: lane -> (slot 16w + 8i + (lane >> 2), 16-byte chunk lane & 3 of the KV head's 64-byte half row), i = 0, 1
  const int kbase = P - 2048 + 128 * rank;""",
"""  int Pk = P;
  if constexpr ((VAR & 65536) != 0) {   // HOIST: the length's first use depends on every prologue load (all issued first)
    uint32_t acc = qw[0][0] | qw[0][1] | qw[1][0] | qw[1][1] | qw[2][0] | qw[2][1] | qw[3][0] | qw[3][1];
    acc |= __float_as_uint(fr) ^ __float_as_uint(ks) ^ __float_as_uint(vs) ^ gv.x ^ nv.x ^ (uint32_t)cl;
    Pk += (acc == 0x7f7f7f7fu && P == -0x7f7f7f7f) ? 1 : 0;   // never true (lengths are non-negative); not foldable
  }
  // ---- 2. keys: lane -> (slot 16w + 8i + (lane >> 2), 16-byte chunk lane & 3 of the KV head's 64-byte half row), i = 0, 1
  const int kbase = Pk - 2048 + 128 * rank;""")
s = s[:i0] + k + s[i1:]
# ---- lean8s
i0 = s.index("__global__ void __launch_bounds__((VAR & 4) ? 2 * LV_NT : LV_NT, 1) lean8s_kernel(")
i1 = s.index("__global__ void __launch_bounds__(L1_NT, 1) lean1s_kernel(", i0)
k = s[i0:i1]
k = rep1(k, """  // ---- 2. keys: warp w gathers key slots 16w..16w+15, lane -> (slot 16w + 8i + (lane >> 2), 16-byte chunk lane & 3), i = 0, 1
  const int kbase = P - 2048 + 128 * rank;                        // position of key slot 0 (P - 2048 is in no token's window)""",
"""  int Pk = P;
  if constexpr ((VAR & 65536) != 0) {   // HOIST: the length's first use depends on every prologue load (all issued first)
    uint32_t acc = qv.x ^ qv.y ^ qv.z ^ qv.w ^ __float_as_uint(fr) ^ __float_as_uint(ks) ^ __float_as_uint(vs) ^ nv.x ^ gv.x ^ (uint32_t)cl;
    Pk += (acc == 0x7f7f7f7fu && P == -0x7f7f7f7f) ? 1 : 0;   // never true (lengths are non-negative); not foldable
  }
  // ---- 2. keys: warp w gathers key slots 16w..16w+15, lane -> (slot 16w + 8i + (lane >> 2), 16-byte chunk lane & 3), i = 0, 1
  const int kbase = Pk - 2048 + 128 * rank;                        // position of key slot 0 (P - 2048 is in no token's window)""")
s = s[:i0] + k + s[i1:]
s = s.replace("auto kern = var == 8195 ? lean1s_kernel<8195> :", "auto kern = var == 65539 ? lean1s_kernel<65539> : var == 8195 ? lean1s_kernel<8195> :")
s = s.replace("auto kern = var == 2115 ? lean8s_kernel<2115> :", "auto kern = var == 65603 ? lean8s_kernel<65603> : var == 2115 ? lean8s_kernel<2115> :")
s = s.replace('load_inline("muse_attn_v576"', 'load_inline("muse_attn_hst"')
open(dst, "w").write(s)
print("wrote", dst)
