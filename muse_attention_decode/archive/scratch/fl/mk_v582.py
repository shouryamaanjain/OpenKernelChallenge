# v582 = v581 + V1F in-flight cap 6 (= the 6-tile prologue; bit 62 on the attn8g3 verify1-full path, G3_V1F_FL = 6)
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep1(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:90])
    s = s.replace(a, b)
rep1("(((pt_prefetch >> 61) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true, false, false, 6, 12> : attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true, false, false, 6, 0>)",
     "(((pt_prefetch >> 61) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true, false, false, 6, 12> : (((pt_prefetch >> 62) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true, false, false, 6, 6> : attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true, false, false, 6, 0>))")
rep1("{8: 1 << 60, 12: 1 << 61}.get(G3_V1F_FL, 0)", "{8: 1 << 60, 12: 1 << 61, 6: 1 << 62}.get(G3_V1F_FL, 0)")
s = s.replace('load_inline("muse_attn_v581"', 'load_inline("muse_attn_v582"')
open(dst, "w").write(s)
print("wrote", dst)
