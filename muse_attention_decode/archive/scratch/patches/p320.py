# v320 = base + attn_kernel global-merge workspace copies (p.ncop): CTA cluster kc adds its rows into copy kc % ncop of
# gpart, the last arriver sums and re-zeroes the ncop copies (plain split-KV without clusters spreads its same-address
# FP32 atomics, as vjeux's decode1 full: 264 splits x 4 copies). Flag bit 28 = 4 copies; Python D1F_NCOP.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)
rep("""  int bshift;        // page index >> bshift = bucket (< 64)
};""", """  int bshift;        // page index >> bshift = bucket (< 64)
  int ncop;          // global-merge workspace copies (attn_kernel): cluster kc adds into copy kc % ncop
};""")
a = s.index("__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {")
z = s.index("// ---------------------------------------------------------------- q_len 8: FP8 wgmma kernel", a)
k = s[a:z]
old_ga = "      } else {\n        ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;"
assert k.count(old_ga) == 1, k.count(old_ga)
k = k.replace(old_ga, "      } else {\n        ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR + (size_t)(kc % p.ncop) * p.B * p.ngrp * ROWS * PSTR;")
old_ga2 = "          float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;\n          red_add_v4"
assert k.count(old_ga2) == 1
k = k.replace(old_ga2, "          float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR + (size_t)(kc % p.ncop) * p.B * p.ngrp * ROWS * PSTR;\n          red_add_v4")
old_last = """    float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
    Part4 a;
    a.m = 0.f; a.l = 0.f; a.o = make_float4(0.f, 0.f, 0.f, 0.f);
    if (act) {
      a.o = __ldcg(reinterpret_cast<const float4*>(ga) + d4);
      a.l = __ldcg(ga + 64);
      reinterpret_cast<float4*>(ga)[d4] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (d4 == 0) ga[64] = 0.f;
    }"""
assert k.count(old_last) == 1
k = k.replace(old_last, """    float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
    const size_t cstr = (size_t)p.B * p.ngrp * ROWS * PSTR;
    Part4 a;
    a.m = 0.f; a.l = 0.f; a.o = make_float4(0.f, 0.f, 0.f, 0.f);
    if (act) {
      #pragma unroll 1
      for (int c = 0; c < p.ncop; c++) {   // the workspace copies, summed and re-zeroed
        float* gc = ga + c * cstr;
        const float4 v = __ldcg(reinterpret_cast<const float4*>(gc) + d4);
        a.o.x += v.x; a.o.y += v.y; a.o.z += v.z; a.o.w += v.w;
        a.l += __ldcg(gc + 64);
        reinterpret_cast<float4*>(gc)[d4] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (d4 == 0) gc[64] = 0.f;
      }
    }""")
s = s[:a] + k + s[z:]
rep("""  p.pt_prefetch = pt_prefetch;
  {   // sorted mode""", """  p.pt_prefetch = pt_prefetch;
  p.ncop = (pt_prefetch & 268435456) ? 4 : 1;   // bit 28: 4 global-merge workspace copies
  {   // sorted mode""")
rep("""D1F_K, D1F_C = 14, 16     # q_len 1 full attention, batch 1""", """D1F_K, D1F_C = 14, 16     # q_len 1 full attention, batch 1
D1F_NCOP = 0              # decode1 full: 4 global-merge workspace copies (flag bit 28) when set""")
rep("""                  | (4194304 if oneh else 0),""", """                  | (4194304 if oneh else 0)
                  | (268435456 if (length == 1 and not cfg["window"] and batch * ngrp == 1 and D1F_NCOP) else 0),""")
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
