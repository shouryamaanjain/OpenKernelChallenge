# p438: attn8q: the length / scale loads before thread 512's ~38 mbarrier inits (which held warp 16's loads, hence the
# gatherer warpgroup's bar.sync 4, back ~0.7 us); the consumers' row copies stay after (critical loads go first).
# usage: p438.py SRC DST MODNAME
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
k0 = s.index("__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {")
k1 = s.index("// ---------------------------------------------------------------- q_len 8, one KV head per CTA", k0)
body = s[k0:k1]
init_start = body.index("  if (tid == 512) {\n    for (int i = 0; i < QS; i++) {")
loads = "  const int s = __ldg(p.seq_lens + b);\n  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);\n"
li = body.index(loads)
assert init_start < li
inits = body[init_start:li]
body = body[:init_start] + loads + inits + body[li + len(loads):]
s = s[:k0] + body + s[k1:]
open(dst, "w").write(s)
print("wrote", dst)
