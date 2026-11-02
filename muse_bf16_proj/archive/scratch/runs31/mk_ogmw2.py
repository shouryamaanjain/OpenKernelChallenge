# og MW=2 twins for o m=256: CTA = 128 weight rows (two 64-row wgmma blocks) x 128 tokens, grid (64, m / 128) = 128 CTAs
# instead of og(256)'s 64 rows x 256 tokens. Per-SM ingest 512 KB (W 256 + x 256) instead of 640 KB (W 128 + x 512).
# The kernel already supports it (og_run: MW > 1 needs m % NT == 0); this adds the instantiations, passes MW from the
# candidate tuple ("og", NT, NWG, KQ, STG, WP, MW) and guards kernel_fn: an MW > 1 og pick only runs when m % NT == 0,
# otherwise the bucket's MW = 1 og candidate that covers m (else the torch fallback).
#   python3 scratch/runs31/mk_ogmw2.py <src.py> <dst.py> <module>
import ast, re, sys
src, dst, mod = sys.argv[1:4]
s = open(src).read()
OGL_NEW = [(128, 1, 1, 6, 1, 0, 2, 1), (128, 1, 1, 5, 1, 0, 2, 1), (128, 2, 1, 6, 1, 0, 2, 1)]
CAND_NEW = [('og', 128, 1, 1, 6, 1, 2), ('og', 128, 1, 1, 5, 1, 2), ('og', 128, 2, 1, 6, 1, 2)]
m_ = re.search(r'^#define OG_LIST (.*)$', s, re.M)
s = s.replace(m_.group(0), m_.group(0) + ''.join(f' OGL{t}' for t in OGL_NEW), 1)
old = 'ext.og_run(st[layer + "_ogpk"] if ch[5] else st[layer], x, out, ch[1], ch[2], ch[3], ch[4], ch[5], st["nodbg"], 0, 1, 1)'
assert s.count(old) == 1
s = s.replace(old, 'ext.og_run(st[layer + "_ogpk"] if ch[5] else st[layer], x, out, ch[1], ch[2], ch[3], ch[4], ch[5], st["nodbg"], 0, '
                   'ch[6] if len(ch) > 6 else 1, 1)')
s = s.replace('    if ch[0] == "og":   # ("og", NT, NWG, KQ, STG, WP): m <= NT',
              '    if ch[0] == "og":   # ("og", NT, NWG, KQ, STG, WP[, MW]): m <= NT, or m % NT == 0 with MW > 1', 1)
g_old = ('    if ch is not None and ch[0] == "dg" and layer == "qkv_gate" and m <= 76:   # dg\'s 128-token tiles lose to cuBLAS there\n'
         '        ch = None\n')
assert s.count(g_old) == 1
s = s.replace(g_old, g_old +
              '    if ch is not None and ch[0] == "og" and len(ch) > 6 and ch[6] > 1 and m % ch[1]:   # MW > 1 og: whole NT-token tiles only\n'
              '        ch = next((c for c in CANDS.get((layer, b), []) if c[0] == "og" and (len(c) <= 6 or c[6] == 1) and m <= c[1]), None)\n')
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
cd[('o', 256)] = list(cd[('o', 256)]) + [c for c in CAND_NEW if c not in cd[('o', 256)]]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{mod}"')
open(dst, 'w').write(s)
print(src, '->', dst, len(s.encode()), 'bytes; o m=256 cands', cd[('o', 256)])
