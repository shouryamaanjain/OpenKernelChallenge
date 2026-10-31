# p404: compile-time cluster sizes for the scored configurations (template CC; the host picks the instance when the
# runtime cluster size matches): attn_kernel decode16/32 sliding (8 / 7), decode16/32 full hidden-sort (2); attn8q (2);
# attn8g3 sliding (3 / 2). Usage: python3 p404.py in.py out.py module_name
import sys
src = open(sys.argv[1]).read()
import re
src = re.sub(r'load_inline\("muse_attn_v\d+"', f'load_inline("{sys.argv[3]}"', src, count=1)
def rep(a, b, cnt=1):
    global src
    n = src.count(a)
    assert n == cnt, (n, a[:100])
    src = src.replace(a, b)
# attn_kernel
rep("template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false>",
    "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0>")
rep("  const int C = (D1S || D1F) ? 16 : cluster_size();   // the decode1 instances always run clusters of 16 (shifts, not divisions)",
    "  const int C = (D1S || D1F) ? 16 : (CC ? CC : cluster_size());   // compile-time cluster sizes: shifts, folded loops (decode1 sliding -6%)")
rep("""  if (l1st == 3 && p.sortn > 0 && p.sortn <= HS_MAXN && page_shift == 0 && (pt_prefetch & 67108864)) {   // hidden sort (bit 26)
    kern = tcm ? attn_kernel<1, 3, true, false, true> : attn_kernel<1, 3, false, false, true>;""",
"""  if (l1st == STAGES && tcm && !(pt_prefetch & 4194304) && C == 8) kern = attn_kernel<1, STAGES, true, false, false, false, false, 8>;   // decode16 sliding
  if (l1st == STAGES && tcm && !(pt_prefetch & 4194304) && C == 7) kern = attn_kernel<1, STAGES, true, false, false, false, false, 7>;   // decode32 sliding
  if (l1st == 3 && p.sortn > 0 && p.sortn <= HS_MAXN && page_shift == 0 && (pt_prefetch & 67108864)) {   // hidden sort (bit 26)
    kern = tcm ? attn_kernel<1, 3, true, false, true> : (C == 2 ? attn_kernel<1, 3, false, false, true, false, false, 2> : attn_kernel<1, 3, false, false, true>);""")
# attn8q
rep("template <int CREG>   // consumer registers after setmaxnreg (gatherers drop to 40)\n__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {",
    "template <int CREG, int CC = 0>   // consumer registers after setmaxnreg (gatherers drop to 40); CC: compile-time cluster size\n__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {")
i = src.index("__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {")
j = src.index("  const int C = cluster_size();", i)
assert j - i < 3000
src = src[:j] + "  const int C = CC ? CC : cluster_size();" + src[j + len("  const int C = cluster_size();"):]
rep("      auto kq = (pt_prefetch & 131072) ? attn8q_kernel<112> : attn8q_kernel<104>;",
    "      auto kq = (pt_prefetch & 131072) ? attn8q_kernel<112> : (C == 2 ? attn8q_kernel<104, 2> : attn8q_kernel<104>);")
# attn8g3
rep("template <bool FULL, bool V1S = false, bool V1F = false>", "template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0>")
i = src.index("__global__ void __launch_bounds__(512, 1) attn8g3_kernel(Params p, int chunk) {")
j = src.index("  const int C = cluster_size();", i)
assert j - i < 3000
src = src[:j] + "  const int C = CC ? CC : cluster_size();" + src[j + len("  const int C = cluster_size();"):]
rep("    auto k3 = window == 0 ? attn8g3_kernel<true> : attn8g3_kernel<false>;",
    "    auto k3 = window == 0 ? attn8g3_kernel<true> : (C == 3 ? attn8g3_kernel<false, false, false, 3> : (C == 2 ? attn8g3_kernel<false, false, false, 2> : attn8g3_kernel<false>));")
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2], len(src))
