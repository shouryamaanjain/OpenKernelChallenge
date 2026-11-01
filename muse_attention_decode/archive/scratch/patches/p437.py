# p437: attn8q section 1 reordered: the consumers' row copies are issued first (a warp's cp.async issue waits for its
# outstanding LDGs), then every thread's length / scale loads, and only then thread 512's ~38 mbarrier inits (they held
# warp 16's loads, hence the gatherer warpgroup's bar.sync 4, back ~0.7 us). usage: p437.py SRC DST MODNAME
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
k0 = s.index("__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {")
k1 = s.index("// ---------------------------------------------------------------- q_len 8, one KV head per CTA", k0)
body = s[k0:k1]
i0 = body.index("  // ---- 1. barriers (the gatherer warpgroup's first thread, before any load")
i1 = body.index("  cp_commit();\n  const int* ptab = p.page_table + (size_t)b * p.max_pages;\n")
old = body[i0:i1]
# pieces
init_start = old.index("  if (tid == 512) {")
init_end = old.index("  const int s = ")
inits = old[init_start:init_end]
loads_end = old.index("  cluster_arrive();\n")
loads = old[init_end:loads_end]
rest = old[loads_end + len("  cluster_arrive();\n"):]   # consumer copies (qkv rows, scl, sinv, gates)
assert "cp_async16(smem_u32(qstg" in rest and "mbarrier.init" in inits and "__ldg(p.seq_lens + b)" in loads
new = ("  // ---- 1. the consumers' row copies first (a warp's cp.async issue waits for its outstanding LDGs), then the length /\n"
       "  // scale loads, then thread 512's barrier inits (before them they held warp 16's loads back ~0.7 us)\n"
       + rest + loads + inits + "  cluster_arrive();\n")
body = body[:i0] + new + body[i1:]
s = s[:k0] + body + s[k1:]
open(dst, "w").write(s)
print("wrote", dst)
