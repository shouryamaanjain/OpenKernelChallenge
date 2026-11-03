# v577 = v576 + verify1-full (attn8g3 V1F, LR, 6-tile prologue) instances with a smaller in-flight cap (FL3 = 8 / 12 instead of
# G3FL_F = 18), host bits 60 / 61 (only decoded on attn_kernel's FB paths, never on the attn8g3 dispatch), Python G3_V1F_FL.
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep1(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:90])
    s = s.replace(a, b)
old = "(g3deep ? (((pt_prefetch >> 24) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true, false, false, 8, 0> : attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true, false, false, 6, 0>)"
new = "(g3deep ? (((pt_prefetch >> 24) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true, false, false, 8, 0> : (((pt_prefetch >> 60) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true, false, false, 6, 8> : (((pt_prefetch >> 61) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true, false, false, 6, 12> : attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true, false, false, 6, 0>)))"
rep1(old, new)
rep1("G3_DEEP_PD8 = False      # ... with 8 prologue tiles on verify1 full (host bit 24)\n",
     "G3_DEEP_PD8 = False      # ... with 8 prologue tiles on verify1 full (host bit 24)\nG3_V1F_FL = 0            # verify1 full (V1F + LR + 6-tile prologue): in-flight tile cap 8 / 12 (bits 60 / 61; 0 = G3FL_F 18)\n")
rep1("                  | ((1 << 24) if (G3_DEEP and G3_DEEP_PD8 and length == 8 and headf and batch == 1) else 0)\n",
     "                  | ((1 << 24) if (G3_DEEP and G3_DEEP_PD8 and length == 8 and headf and batch == 1) else 0)\n"
     "                  | ({8: 1 << 60, 12: 1 << 61}.get(G3_V1F_FL, 0) if (G3_DEEP and not G3_DEEP_PD8 and length == 8 and headf and batch == 1) else 0)\n")
s = s.replace('load_inline("muse_attn_v576"', 'load_inline("muse_attn_v577"')
open(dst, "w").write(s)
print("wrote", dst)
