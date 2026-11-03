# v578 = v577 + verify32-sliding (attn8g3 FX C2, LR) instance with a smaller startup burst: 3 prologue tiles / 3 in flight
# (PD3 / FL3 = 3 instead of G3PD / G3FL = 4); host bit 62 (only decoded on attn_kernel's decode-sliding FB path), G3_SMALL_SHAPES.
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep1(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:90])
    s = s.replace(a, b)
old = "(g3deep ? attn8g3_kernel<false, false, false, 2, true, false, false, false, false, true, false, false, 6, 6> : attn8g3_kernel<false, false, false, 2, true, false, false, false, false, true>)"
new = "(g3deep ? attn8g3_kernel<false, false, false, 2, true, false, false, false, false, true, false, false, 6, 6> : (((pt_prefetch >> 62) & 1) ? attn8g3_kernel<false, false, false, 2, true, false, false, false, false, true, false, false, 3, 3> : attn8g3_kernel<false, false, false, 2, true, false, false, false, false, true>))"
rep1(old, new)
rep1("G3_V1F_FL = 0            #", "G3_SMALL_SHAPES = ()     # attn8g3 FX C2 LR sliding (batch, 1) shapes with a 3-tile prologue / 3 in flight (bit 62)\nG3_V1F_FL = 0            #")
rep1("                  | ({8: 1 << 60, 12: 1 << 61}.get(G3_V1F_FL, 0) if (G3_DEEP and not G3_DEEP_PD8 and length == 8 and headf and batch == 1) else 0)\n",
     "                  | ({8: 1 << 60, 12: 1 << 61}.get(G3_V1F_FL, 0) if (G3_DEEP and not G3_DEEP_PD8 and length == 8 and headf and batch == 1) else 0)\n"
     "                  | ((1 << 62) if (length == 8 and cfg[\"window\"] and G3 and (batch, 1) in G3_SMALL_SHAPES) else 0)\n")
s = s.replace('load_inline("muse_attn_v577"', 'load_inline("muse_attn_v578"')
open(dst, "w").write(s)
print("wrote", dst)
