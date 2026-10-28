"""v238 = v232 + a two-CTAs-per-SM o-proj: _OGRID 255 launches wgemm with 264 CTAs x 4 stages (<= 4 units each, all
prefetched before the PDL wait; ~74 KB of shared memory, 48 registers x 320 threads) so two consumer pairs per SM chew
through the post-wait units (local per-unit stamps: one CTA per SM consumed ~0.26 us per unit, 9 units after the wait).
usage: build_v238.py sub_v232.py out.py"""
import re, sys
SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
m = re.search(r'^CUDA_SRC\s*=\s*r?"""', s, re.M)
j = s.index('"""', m.end())
a = s[m.end():j]


def sub1(text, old, new, cnt=1):
    assert text.count(old) == cnt, (old[:100], text.count(old))
    return text.replace(old, new)


blk_old = """    if (TN == 8 && grid) wgemm_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, grid);
    else if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 16) wgemm_launch<16, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);"""
blk_new = """    if (grid == 255 && TN == 8) wgemm_launch<8, 4>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, 264);   // v238
    else if (grid == 255 && TN == 16) wgemm_launch<16, 4>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, 264);
    else if (grid == 255 && TN == 32) wgemm_launch<32, 4>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, 264);
    else if (TN == 8 && grid) wgemm_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, grid);
    else if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 16) wgemm_launch<16, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);"""
k = a.index("void wgemm(torch::Tensor wpk")
kk = a.index(blk_old, k)
assert kk < a.index("void wgemmw(", k)
a = a[:kk] + blk_new + a[kk + len(blk_old):]
s = s[:m.end()] + a + s[j:]
# python: _OGRID for T <= 8 (existing); _OGRID32 for 8 < T <= 32 (new, sliding and full)
old = "        og_ = _OGRID if (T <= 8 and _OGRID and (window or _OGRID_FULL)) else 0"
s = sub1(s, old, "        og_ = _OGRID if (T <= 8 and _OGRID and (window or _OGRID_FULL)) else (_OGRID32 if (8 < T <= 32 and _OGRID32 == 255) else 0)")
s = sub1(s, "_OGRID_FULL = 0\n", "_OGRID_FULL = 0\n_OGRID32 = 0   # v238: 255 = the o-proj as 264 CTAs x 4 stages also for 8 < T <= 32\n")
assert s.count('"muse_layer_v232"') == 1
s = s.replace('"muse_layer_v232"', '"muse_layer_v238"')
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
