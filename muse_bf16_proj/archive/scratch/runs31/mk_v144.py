# Build <dst> from <src: sub_v143mxs.py> after tonight's H200 verdicts:
#   --mx-drop m1,m8        drop the MX twins (rd code bit 58) of these qkv buckets (keep the rest)
#   --slice-keep 1,2,8,4;1,2,32,1   keep only these (MT,ST,WK,CS) structures in the unpooler slice buckets (m=1 / 8)
#   --add layer:m:code[,..]   add rd candidates by full tuple text "layer:m:('rd', MT, ST, WK, CS, code)" (struct winners)
#   --drop-bq m8           drop BQ candidates (code bit 24) of these qkv buckets
#   --drop layer:m:(cand)  remove one candidate from a bucket (judge evidence against it)
# Unreferenced RD_XLIST entries of dropped candidates are removed; added ones get RDX entries (KUC from the layer's KB).
#   python3 scratch/runs31/mk_v144.py <src.py> <dst.py> <module> [options]
import re, sys, ast, argparse
ap = argparse.ArgumentParser()
ap.add_argument('src'); ap.add_argument('dst'); ap.add_argument('mod')
ap.add_argument('--mx-drop', default='')
ap.add_argument('--slice-keep', default='')
ap.add_argument('--add', action='append', default=[])
ap.add_argument('--drop-bq', default='')
ap.add_argument('--drop', action='append', default=[])   # 'layer:m:(cand)' to remove from a bucket
a = ap.parse_args()
src = open(a.src).read()
KB = {'pooler': 128, 'qkv_gate': 128, 'o': 16, 'unpooler': 64}
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
before = sum(len(v) for v in cd.values())
for b in [s for s in a.mx_drop.split(',') if s]:
    key = ('qkv_gate', int(b.lstrip('m')))
    cd[key] = [c for c in cd[key] if not (c[0] == 'rd' and len(c) > 5 and (c[5] >> 58) & 1)]
for b in [s for s in a.drop_bq.split(',') if s]:
    key = ('qkv_gate', int(b.lstrip('m')))
    cd[key] = [c for c in cd[key] if not (c[0] == 'rd' and len(c) > 5 and (c[5] >> 24) & 1)]
if a.slice_keep:
    keep = {tuple(int(v) for v in s.split(',')) for s in a.slice_keep.split(';')}
    for m in (1, 8):
        cd[('unpooler', m)] = [c for c in cd[('unpooler', m)] if c[0] != 'rd' or tuple(c[1:5]) in keep]
for spec in a.drop:
    layer, m, tup = spec.split(':', 2)
    c = ast.literal_eval(tup); key = (layer, int(m))
    assert c in cd[key], ('not in bucket', key, c)
    cd[key] = [x for x in cd[key] if x != c]
    assert cd[key], ('bucket would be empty', key)
add_rdx = []
for s in a.add:
    layer, m, tup = s.split(':', 2)
    c = ast.literal_eval(tup)
    key = (layer, int(m))
    if c not in cd[key]: cd[key] = list(cd[key]) + [c]
    if c[0] == 'rd':
        kuc = KB[layer] // (c[4] * c[3]) if (c[5] >> 5) & 1 else 0
        add_rdx.append((c[1], c[2], c[3], c[4], kuc, c[5]))
used = {(c[1], c[2], c[3], c[4], c[5]) for v in cd.values() for c in v if c[0] == 'rd' and len(c) > 5}
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
kept = [e for e in ents if (int(e[0]), int(e[1]), int(e[2]), int(e[3]), int(e[5])) in used or not ((int(e[5]) >> 58) & 1 or (int(e[2]), int(e[3])) in ((32, 1), (16, 2)))]
for t in add_rdx:
    if tuple(str(v) for v in t) not in kept: kept.append(tuple(str(v) for v in t))
src = src.replace(xl.group(0), '#define RD_XLIST ' + ' '.join(f'RDX({", ".join(e)})' for e in kept), 1)
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k0 + 1] + "\n".join(lines) + src[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{a.mod}"')
open(a.dst, 'w').write(src)
print(a.src, '->', a.dst, len(src.encode()), 'bytes; cands', before, '->', sum(len(v) for v in cd.values()), '; RDX', len(ents), '->', len(kept))
