# Timing-only variants of tierA_lossless.cu to attribute the cost of the lossless edits (their outputs are WRONG):
#   norowsum: no f32 row-sum accumulation (l stays 0)      notable: RoPE (cos, sin) = (1, 0), no table reads
import os
H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(H, "..", "tierA_lossless.cu")).read()
def rep(s, old, new, n=1):
    assert s.count(old) == n, (old[:70], s.count(old))
    return s.replace(old, new)
a = src
a = rep(a, "        if (i & 2) rs1 += e[i]; else rs0 += e[i];\n", "")
a = rep(a, "        rs[(i & 2) >> 1] += ea[i];\n        rs[2 + ((i & 2) >> 1)] += eb[i];\n", "")
a = rep(a, "  l += e0;\n  l += e1;\n", "")
open(os.path.join(H, "v_norowsum.cu"), "w").write(a)
b = src
b = rep(b, """        const float* row = p.cos_sin + spos[j] * 64;
        sct[2 * k] = __ldg(row + i);
        sct[2 * k + 1] = __ldg(row + 32 + i);""", """        sct[2 * k] = 1.f + 0.f * (float)(spos[j] + i);
        sct[2 * k + 1] = 0.f;""", 2)
b = rep(b, """    const float* row = p.cos_sin + __ldg(p.positions + tok0 + (tid >> 5)) * 64;
    sct[tid] = make_float2(__ldg(row + (tid & 31)), __ldg(row + 32 + (tid & 31)));""", """    sct[tid] = make_float2(1.f, 0.f);""")
open(os.path.join(H, "v_notable.cu"), "w").write(b)
print("ok")
