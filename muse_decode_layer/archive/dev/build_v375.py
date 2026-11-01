"""v375 = v374 + CC: the attention session's compile-time cluster sizes (their v402 + p404 subset, H200 ab91: d1s -0.22,
d16f -0.74, v16s -0.19, v32s -0.16 us): attn_kernel's D1S / D1F instances use C = 16 (shifts, folded merge loops), a
template CC selects a compile-time C for the hidden-sort instance (C = 2) and attn8g3 sliding (C = 3 / 2) when the runtime
cluster size matches. attn8q keeps the runtime C (their CC = 2 instance lost 2.7 us).
usage: python3 dev/build_v375.py sub_v374.py sub_v375.py"""
import sys

src, out = sys.argv[1:3]
s = open(src).read()
i = s.index('ATTN_SRC = r"""')
j = s.index('"""', i + 14)
a = s[i:j]


def rp(t, old, new, cnt=1):
    n = t.count(old)
    assert n == cnt, (old[:100], n)
    return t.replace(old, new)


sig = "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false>"
a = rp(a, sig, sig[:-1] + ", int CC = 0>")
g = a.index("__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {")
c = a.index("const int C = cluster_size();", g)
assert c - g < 3000
a = a[:c] + "const int C = (D1S || D1F) ? 16 : (CC ? CC : cluster_size());   // v375: compile-time cluster sizes" + a[c + len("const int C = cluster_size();"):]
a = rp(a, "    kern = tcm ? attn_kernel<1, 3, true, false, true> : attn_kernel<1, 3, false, false, true>;",
       "    kern = tcm ? attn_kernel<1, 3, true, false, true> : (C == 2 ? attn_kernel<1, 3, false, false, true, false, false, 2> : attn_kernel<1, 3, false, false, true>);   // v375")
sig3 = "template <bool FULL, bool V1S = false, bool V1F = false>"
a = rp(a, sig3, "template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0>")
g = a.index("__global__ void __launch_bounds__(512, 1) attn8g3_kernel(Params p, int chunk) {")
c = a.index("const int C = cluster_size();", g)
assert c - g < 3000
a = a[:c] + "const int C = CC ? CC : cluster_size();   // v375" + a[c + len("const int C = cluster_size();"):]
a = rp(a, "    auto k3 = window == 0 ? attn8g3_kernel<true> : attn8g3_kernel<false>;",
       "    auto k3 = window == 0 ? attn8g3_kernel<true> : (C == 3 ? attn8g3_kernel<false, false, false, 3> : (C == 2 ? attn8g3_kernel<false, false, false, 2> : attn8g3_kernel<false>));   // v375")
s = s[:i] + a + s[j:]
s = s.replace('_ATTN_NAME = "muse_layer_v372_attn"', '_ATTN_NAME = "muse_layer_v375_attn"', 1)
open(out, "w").write(s)
print("wrote", out, len(s))
