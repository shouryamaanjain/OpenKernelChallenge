"""WGS cost tables as single-valued macros (nvcc splits comma-valued -D flags): OKC_WGSB2..8 / OKC_WGSA2..8 default
to the current entries, so -DOKC_WGSB2=108 etc. can be passed as ordinary build defines. Default build unchanged.
usage: python tools/patch_wgstab.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()
A = [135, 140, 158, 173, 185, 200, 207]
B = [104, 115, 123, 132, 144, 156, 174]


def rep(a, b):
    global src
    assert src.count(a) == 1, (a[:60], src.count(a))
    src = src.replace(a, b)


def block(p, vals):
    return "".join(f"#ifndef OKC_WGS{p}{i}\n#define OKC_WGS{p}{i} {v}\n#endif\n" for i, v in zip(range(2, 9), vals))


rep("#define OKC_WGSA OKC_WGSA1, 135, 140, 158, 173, 185, 200, 207",
    "#define OKC_WGSA OKC_WGSA1, OKC_WGSA2, OKC_WGSA3, OKC_WGSA4, OKC_WGSA5, OKC_WGSA6, OKC_WGSA7, OKC_WGSA8")
rep("#define OKC_WGSB OKC_WGSB1, 104, 115, 123, 132, 144, 156, 174",
    "#define OKC_WGSB OKC_WGSB1, OKC_WGSB2, OKC_WGSB3, OKC_WGSB4, OKC_WGSB5, OKC_WGSB6, OKC_WGSB7, OKC_WGSB8")
# the per-entry defaults go right before the first table's #ifndef
rep("#ifndef OKC_WGSA1\n", block("A", A) + block("B", B) + "#ifndef OKC_WGSA1\n")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
