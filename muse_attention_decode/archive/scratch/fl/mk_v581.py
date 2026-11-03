# v581 = v579 + v32s attn8g3 FX C2 LR with PD3 / FL3 = 2 (bit 61 on that sliding path; G3_TINY_SHAPES) and attn8ys FLY = 2 (bit 62
# on the attn8ys path; YS_FL = 2): more points on the H200 burst-size curves.
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep1(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:90])
    s = s.replace(a, b)
rep1("(((pt_prefetch >> 62) & 1) ? attn8g3_kernel<false, false, false, 2, true, false, false, false, false, true, false, false, 3, 3> : attn8g3_kernel<false, false, false, 2, true, false, false, false, false, true>)",
     "(((pt_prefetch >> 62) & 1) ? attn8g3_kernel<false, false, false, 2, true, false, false, false, false, true, false, false, 3, 3> : (((pt_prefetch >> 61) & 1) ? attn8g3_kernel<false, false, false, 2, true, false, false, false, false, true, false, false, 2, 2> : attn8g3_kernel<false, false, false, 2, true, false, false, false, false, true>))")
rep1("(((pt_prefetch >> 60) & 1) ? attn8ys_kernel<3, true, false, false, 3> : (((pt_prefetch >> 61) & 1) ? attn8ys_kernel<3, true, false, false, 4> : attn8ys_kernel<3, true>))",
     "(((pt_prefetch >> 60) & 1) ? attn8ys_kernel<3, true, false, false, 3> : (((pt_prefetch >> 61) & 1) ? attn8ys_kernel<3, true, false, false, 4> : (((pt_prefetch >> 62) & 1) ? attn8ys_kernel<3, true, false, false, 2> : attn8ys_kernel<3, true>)))")
rep1("G3_SMALL_SHAPES = ()     #", "G3_TINY_SHAPES = ()      # attn8g3 FX C2 LR sliding (batch, 1) shapes with a 2-tile prologue / 2 in flight (bit 61)\nG3_SMALL_SHAPES = ()     #")
rep1("                  | ({3: 1 << 60, 4: 1 << 61}.get(YS_FL, 0) if (length == 8 and cfg[\"window\"] and batch == 16) else 0)\n",
     "                  | ({3: 1 << 60, 4: 1 << 61, 2: 1 << 62}.get(YS_FL, 0) if (length == 8 and cfg[\"window\"] and batch == 16) else 0)\n"
     "                  | ((1 << 61) if (length == 8 and cfg[\"window\"] and G3 and (batch, 1) in G3_TINY_SHAPES) else 0)\n")
s = s.replace('load_inline("muse_attn_v579"', 'load_inline("muse_attn_v581"')
open(dst, "w").write(s)
print("wrote", dst)
