# p408 (on v407): lean8s with its host-guaranteed shape constants (Hkv 2, Hq 16) and attn8g3 batched-sliding instances
# with fixed launch facts (K 1, 2 KV heads, page 1, RoPE). Usage: p408.py in.py out.py module
import sys, re
src = open(sys.argv[1]).read()
src = re.sub(r'load_inline\("muse_attn_v\d+"', f'load_inline("{sys.argv[3]}"', src, count=1)
def rep(a, b, cnt=1):
    global src
    n = src.count(a); assert n == cnt, (n, a[:100]); src = src.replace(a, b)
# lean8s: Hkv / Hq constants
j = src.index("__global__ void __launch_bounds__(LV_NT, 1) lean8s_kernel(Params p) {")
e = src.index("void run(", j) if "void run(" in src[j:] else len(src)
body = src[j:e]
nh = body.count("p.Hkv"); nq = body.count("p.Hq")
body = body.replace("p.Hkv", "LV_HKV").replace("p.Hq", "LV_HQ")
body = body.replace("__global__ void __launch_bounds__(LV_NT, 1) lean8s_kernel(Params p) {",
                    "__global__ void __launch_bounds__(LV_NT, 1) lean8s_kernel(Params p) {\n  constexpr int LV_HKV = 2, LV_HQ = 16;   // the host runs lean8s only for 16 query and 2 KV heads", 1)
src = src[:j] + body + src[e:]
print("lean8s replaced", nh, "Hkv,", nq, "Hq")
# attn8g3: FX flag (batched sliding facts)
rep("template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0>", "template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0, bool FX = false>")
rep("""  const int Kp = V1S ? 1 : (V1F ? 15 : p.K), Hkvp = (V1S || V1F) ? 2 : p.Hkv, psh = (V1S || V1F) ? 0 : p.page_shift,
            rope = V1S ? 1 : (V1F ? 0 : p.rope);
  const int kc = V1S ? 0 : (V1F ? cid % 15 : cid % Kp), rest = V1S ? cid : (V1F ? cid / 15 : cid / Kp);
  const int hkv = (V1S || V1F) ? (rest & 1) : rest % Hkvp, b = (V1S || V1F) ? (rest >> 1) : rest / Hkvp;""",
"""  // FX (batched sliding): K = 1, 2 KV heads, page 1, RoPE
  const int Kp = (V1S || FX) ? 1 : (V1F ? 15 : p.K), Hkvp = (V1S || V1F || FX) ? 2 : p.Hkv, psh = (V1S || V1F || FX) ? 0 : p.page_shift,
            rope = (V1S || FX) ? 1 : (V1F ? 0 : p.rope);
  const int kc = (V1S || FX) ? 0 : (V1F ? cid % 15 : cid % Kp), rest = (V1S || FX) ? cid : (V1F ? cid / 15 : cid / Kp);
  const int hkv = (V1S || V1F || FX) ? (rest & 1) : rest % Hkvp, b = (V1S || V1F || FX) ? (rest >> 1) : rest / Hkvp;""")
rep("    auto k3 = window == 0 ? attn8g3_kernel<true> : (C == 3 ? attn8g3_kernel<false, false, false, 3> : (C == 2 ? attn8g3_kernel<false, false, false, 2> : attn8g3_kernel<false>));",
    """    const bool g3fx = window != 0 && K == 1 && Hkv == 2 && page_shift == 0 && rope;
    auto k3 = window == 0 ? attn8g3_kernel<true> : (C == 3 ? (g3fx ? attn8g3_kernel<false, false, false, 3, true> : attn8g3_kernel<false, false, false, 3>)
                                                  : (C == 2 ? (g3fx ? attn8g3_kernel<false, false, false, 2, true> : attn8g3_kernel<false, false, false, 2>) : attn8g3_kernel<false>));""")
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2], len(src))
