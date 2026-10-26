"""v162 = v161 with moe8 built for 16 consumer warps (each 256 K of a W13 m-tile, 4 W2 records per stage; 3 ring slots;
fused T = 1 mode compiled out for shared memory). NOLOAD (H200 compute proxy) equal to 8 warps (12% more instructions
at 13% higher issue rate), but faster when memory-bound on the H100 (d16-like 102 -> 95, d32-like 148 -> 139 us).
python build_v162.py [base] [out] [tag]"""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v161.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v162.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v162"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


rep('''MOE8_SRC = r"""
#include <torch/extension.h>''', '''MOE8_SRC = r"""
#define M8_NCW 16
#define M8_NSLOT 3
#define M8_NOFUSED
#include <torch/extension.h>''')
s = re.sub(r'"muse_layer_v\d+(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
