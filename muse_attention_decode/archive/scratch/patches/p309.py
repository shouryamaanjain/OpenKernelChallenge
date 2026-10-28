# v309 = base + attn8g3 V1S instance (verify1 sliding: q_len 8, one request, page 1, K = 1, 2 KV heads, RoPE): the
# launch-time facts compile-time (no divisions before the length load, constant page shift / RoPE / K paths).
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)
rep("template <bool FULL>   // full attention / sliding windows compiled apart (a branch of one perturbed the other's code)\n__global__ void __launch_bounds__(512, 1) attn8g3_kernel(Params p, int chunk) {",
    "template <bool FULL, bool V1S = false>   // full attention / sliding windows compiled apart (a branch of one perturbed the other's code);\n"
    "// V1S: verify1 sliding (one request, page 1, K = 1, 2 KV heads, RoPE) with those facts compile-time\n"
    "__global__ void __launch_bounds__(512, 1) attn8g3_kernel(Params p, int chunk) {")
a = s.index("__global__ void __launch_bounds__(512, 1) attn8g3_kernel(Params p, int chunk) {"); z = s.index("}  // namespace", a)
k = s[a:z]
# kernel body uses -> specialized names (applied BEFORE the declarations are inserted)
k = k.replace("p.K", "Kp").replace("p.Hkv", "Hkvp").replace("p.page_shift", "psh").replace("p.rope", "rope")
old = "  const int kc = cid % Kp, rest = cid / Kp, hkv = rest % Hkvp, b = rest / Hkvp;"
assert k.count(old) == 1
k = k.replace(old, "  const int Kp = V1S ? 1 : p.K, Hkvp = V1S ? 2 : p.Hkv, psh = V1S ? 0 : p.page_shift, rope = V1S ? 1 : p.rope;\n"
              "  const int kc = V1S ? 0 : cid % Kp, rest = V1S ? cid : cid / Kp, hkv = V1S ? (rest & 1) : rest % Hkvp, b = V1S ? (rest >> 1) : rest / Hkvp;")
# any use of the specialized names before their declaration must read the parameter
pre, post = k.split("  const int Kp = V1S ? 1 : p.K,", 1)
pre = pre.replace("Kp", "p.K").replace("Hkvp", "p.Hkv").replace("psh", "p.page_shift").replace("rope", "p.rope")
k = pre + "  const int Kp = V1S ? 1 : p.K," + post
s = s[:a] + k + s[z:]
rep("""    auto k3 = window == 0 ? attn8g3_kernel<true> : attn8g3_kernel<false>;""",
    """    auto k3 = window == 0 ? attn8g3_kernel<true> : attn8g3_kernel<false>;
    if (window != 0 && B == 1 && K == 1 && Hkv == 2 && page_shift == 0 && rope) k3 = attn8g3_kernel<false, true>;   // verify1 sliding""")
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
