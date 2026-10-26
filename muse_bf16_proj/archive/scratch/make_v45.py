# v45 = v44 kernels with CANDS pinned to the best judge-measured routes per shape (scratch/route_stats.py over
# v39 .. v44): the in-prepare tuner only picks between near-equal candidates, so its noise cannot cost ~1 us.
import sys, re
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out_name = sys.argv[1] if len(sys.argv) > 1 else 'src/sub45_tmpl.py'
s = open(root + 'src/sub44_tmpl.py').read()
s = s.replace('load_inline("muse_proj_v44"', 'load_inline("muse_proj_v45"').replace('(v44).', '(v45).')
PIN = '''CANDS = {
    ("qkv_gate", 1): [("sk18", 4), ("sk16", 8, 2, 4, 16)],
    ("qkv_gate", 8): [("sk16", 8, 2, 4, 16)],
    ("qkv_gate", 16): [("mk", 16, 4, 3, 4), ("mke", 16, 4, 3, 4)],
    ("qkv_gate", 32): [("mk", 32, 4, 3, 4), ("mke", 32, 4, 3, 4)],
    ("pooler", 1): [("sk16", 8, 2, 3, 16)],
    ("pooler", 8): [("rd", 1, 1, 16, 1, 5)],
    ("pooler", 16): [("mk", 16, 4, 2), ("sk16", 16, 2, 3, 16)],
    ("pooler", 32): [("mk", 32, 4, 2, 4), ("mke", 32, 4, 2, 3)],
    ("o", 1): [("sk15", 128, 4), ("sk15", 128, 3)],
    ("o", 8): [("rd", 1, 1, 4, 1, 5)],
    ("o", 16): [("cublas",), ("rd", 2, 2, 4, 1)],
    ("o", 32): [("cublas",)],
    ("unpooler", 1): [("sk15", 64, 4)],
    ("unpooler", 8): [("sk15", 64, 3), ("sk15", 64, 4)],
    ("unpooler", 16): [("mk", 16, 4, 1, 4), ("mke", 16, 4, 1, 3)],
    ("unpooler", 32): [("mke", 32, 4, 1, 3), ("mk", 32, 4, 1, 4)],
    ("qkv_gate", 128): [("dg", 128, 80, 4, 107)],
    ("pooler", 128): [("lt", 3, (66, 15, 1, 0, 0, 5, 35, 0, 5)), ("lt", 1, (66, 15, 1, 0, 0, 5, 35, 0, 5))],
    ("unpooler", 128): [("lt", 3, (66, 18, 1, 0, 0, 4, 35, 0, 5))],
    ("o", 128): [("lt", 1, (66, 18, 1, 0, 0, 4, 35, 0, 2))],
    ("qkv_gate", 256): [("lt", 0, (66, 124, 1, 0, 0, 0, 35, 0, 2))],
    ("pooler", 256): [("lt", 3, (66, 18, 1, 0, 0, 0, 35, 0, 2)), ("lt", 1, (66, 18, 1, 0, 0, 0, 35, 0, 2))],
    ("unpooler", 256): [("lt", 1, (66, 20, 1, 0, 0, 0, 35, 0, 2)), ("lt", 0, (66, 20, 1, 0, 0, 5, 35, 0, 2))],
    ("o", 256): [("lt", 1, (66, 21, 1, 0, 0, 4, 35, 0, 2))],
    ("router", 1): [("rt14",)],
    ("router", 8): [("rt2",), ("rrb", 8, 8)],
    ("router", 16): [("rtw", 64, 32, 16, 8)],
    ("router", 32): [("rtw", 64, 32, 16, 8)],
    ("router", 128): [("rtw", 128, 32, 16, 6)],
    ("router", 256): [("rtw", 128, 32, 8, 6)],
}
'''
i = s.index('CANDS = {')
j = s.index('\n}\n', i) + 3
s = s[:i] + PIN + s[j:]
open(root + out_name, 'w').write(s)
print("wrote", out_name)
