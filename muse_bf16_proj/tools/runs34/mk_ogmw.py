# exp49 = <src> + og MW = 2 twins for o m=256: 128-row x 128-token CTAs on a (64, 2) grid instead of the 64-row x
# 256-token CTAs of the pick (128 CTAs either way). Per-SM ingest 512 KB (W 256 + x 256) instead of 640 KB (W 128 +
# x 512); shared-memory traffic per MAC unchanged (two consumer warpgroups read the same x tile). H200 question: is og
# o m=256 per-SM-ingest bound (twin wins ~0.5-1.3 us) or smem bound (tie)? The H100 is DRAM bound there and cannot say.
#   python3 scratch/runs34/mk_ogmw.py <src.py> <dst.py> <module>
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:100]); s = s.replace(old, new)
m = re.search(r"#define OG_LIST (.*)\n", s)
assert m and s.count("#define OG_LIST ") == 1
INST = " OGL(128, 1, 1, 6, 1, 0, 2, 1) OGL(128, 1, 1, 5, 1, 0, 2, 1) OGL(128, 1, 1, 6, 1, 4096, 2, 1)"
s = s[:m.end(1)] + INST + s[m.end(1):]
# dispatch: MW from the candidate tuple (8th field; default 1)
sub1('ext.og_run(st[layer + "_ogpk"] if ch[5] else st[layer], x, out, ch[1], ch[2], ch[3], ch[4], ch[5], st["nodbg"], ch[6] if len(ch) > 6 else 0, 1, 1)',
     'ext.og_run(st[layer + "_ogpk"] if ch[5] else st[layer], x, out, ch[1], ch[2], ch[3], ch[4], ch[5], st["nodbg"], ch[6] if len(ch) > 6 else 0, ch[7] if len(ch) > 7 else 1, 1)')
sub1('    if ch[0] == "og":   # ("og", NT, NWG, KQ, STG, WP): m <= NT',
     '    if ch[0] == "og":   # ("og", NT, NWG, KQ, STG, WP[, abl[, MW]]): m <= NT, or MW > 1 and m % NT == 0 (mk_ogmw.py)')
# nearby shapes: og MW > 1 needs m % NT == 0 (og_run TORCH_CHECK); o m = 129..255 falls back to the 256-token og
sub1('''    if ch is not None and ch[0] == "dg" and layer == "qkv_gate" and m <= 76:   # dg's 128-token tiles lose to cuBLAS there
        ch = None
''', '''    if ch is not None and ch[0] == "dg" and layer == "qkv_gate" and m <= 76:   # dg's 128-token tiles lose to cuBLAS there
        ch = None
    if ch is not None and ch[0] == "og" and len(ch) > 7 and ch[7] > 1 and m % ch[1]:   # og MW > 1 needs m % NT == 0
        ch = ("og", 256, 1, 1, 5, 1)
''')
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
add = [('og', 128, 1, 1, 6, 1, 0, 2), ('og', 128, 1, 1, 5, 1, 0, 2), ('og', 128, 1, 1, 6, 1, 4096, 2)]
for c in add:
    if c not in cd[('o', 256)]: cd[('o', 256)] = list(cd[('o', 256)]) + [c]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; o m=256:', cd[('o', 256)])
