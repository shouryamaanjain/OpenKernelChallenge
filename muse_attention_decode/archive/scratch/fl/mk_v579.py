# v579 = v578 + attn8ys (verify16 sliding) in-flight cap template FLY (3 / 4 instead of GWFL = 9: with 6 tiles per CTA the whole
# window went out in one burst); host bits 60 / 61 on the attn8ys path (disjoint from v577's attn8g3-V1F use), Python YS_FL.
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep1(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:90])
    s = s.replace(a, b)
rep1("template <int CC, bool LR = false, bool SP = false, bool DC = false>   // cluster size; LR: late slot release + incremental slot / parity; SP: speculative softmax; DC: dynamic tile claims\n__global__ void __launch_bounds__(512, 1) attn8ys_kernel(",
     "template <int CC, bool LR = false, bool SP = false, bool DC = false, int FLY = 0>   // cluster size; LR: late slot release + incremental slot / parity; SP: speculative softmax; DC: dynamic tile claims; FLY: in-flight tile cap (0 = GWFL)\n__global__ void __launch_bounds__(512, 1) attn8ys_kernel(")
i0 = s.index("__global__ void __launch_bounds__(512, 1) attn8ys_kernel(")
i1 = s.index("__global__ void __maxnreg__(96) attn8g4_kernel(", i0)
k = s[i0:i1]
old = "      if (tl >= GWFL) mbar_wait_cta(full0 + 8 * ((tl - GWFL) % GSW), ((tl - GWFL) / GSW) & 1);  // tile tl - GWFL landed"
new = "      constexpr int GWFLY = FLY ? FLY : GWFL;\n      if (tl >= GWFLY) mbar_wait_cta(full0 + 8 * ((tl - GWFLY) % GSW), ((tl - GWFLY) / GSW) & 1);  // tile tl - GWFLY landed"
assert k.count(old) == 1
k = k.replace(old, new)
s = s[:i0] + k + s[i1:]
rep1("(ylr ? (ysp ? attn8ys_kernel<3, true, true> : attn8ys_kernel<3, true>) :",
     "(ylr ? (ysp ? attn8ys_kernel<3, true, true> : (((pt_prefetch >> 60) & 1) ? attn8ys_kernel<3, true, false, false, 3> : (((pt_prefetch >> 61) & 1) ? attn8ys_kernel<3, true, false, false, 4> : attn8ys_kernel<3, true>))) :")
rep1("G3_SMALL_SHAPES = ()     #", "YS_FL = 0                # attn8ys (verify16 sliding, LR): in-flight tile cap 3 / 4 (bits 60 / 61 on the attn8ys path; 0 = 9)\nG3_SMALL_SHAPES = ()     #")
rep1("                  | ((1 << 62) if (length == 8 and cfg[\"window\"] and G3 and (batch, 1) in G3_SMALL_SHAPES) else 0)\n",
     "                  | ((1 << 62) if (length == 8 and cfg[\"window\"] and G3 and (batch, 1) in G3_SMALL_SHAPES) else 0)\n"
     "                  | ({3: 1 << 60, 4: 1 << 61}.get(YS_FL, 0) if (length == 8 and cfg[\"window\"] and batch == 16) else 0)\n")
s = s.replace('load_inline("muse_attn_v578"', 'load_inline("muse_attn_v579"')
open(dst, "w").write(s)
print("wrote", dst)
