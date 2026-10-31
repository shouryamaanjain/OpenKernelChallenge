# Build scratch/runs31/sub_v114qs2.py = sub_v113vee2 + rd cluster-pair K-split twins at 8 warps (qkv: 288 CTAs x 8
# warps instead of 144 x 16; pooler: 512 x 8) of every existing qkv / pooler m=1 / m=8 rd candidate, + owner-split
# (OPT 4) variants of the NE ones; plus the unpooler m=8 VEE rd winner offered at unpooler m=1.
import ast
src = open('scratch/runs31/sub_v113vee2.py').read()
src = src.replace('load_inline("muse_proj_v113vee2"', 'load_inline("muse_proj_v114qs2"', 1)
assert 'muse_proj_v114qs2' in src
k = src.index("\nCANDS = {")
e = src.index("\n}\n", k)
cd = ast.literal_eval(src[k + len("\nCANDS = "):e + 2])
add, rdx = {}, set()
for layer in ('qkv_gate', 'pooler'):
    for m in (1, 8):
        new = []
        for c in cd[(layer, m)]:
            if c[0] != 'rd' or c[1:5] != (1, 1, 16, 1):
                continue
            code = c[5]
            variants = [code]
            if ((code >> 6) & 15) & 8 and not ((code >> 6) & 15) & 4:   # NE without owner split: add the owner twin
                variants.append(code + 256)
            for v in variants:
                if ('rd', 1, 1, 8, 2, v) not in new:
                    new.append(('rd', 1, 1, 8, 2, v))
                    rdx.add(f'RDX(1, 1, 8, 2, 8, {v})')
        add[(layer, m)] = new
# 16-warp cluster pairs for qkv (288 CTAs x 16 warps, KUC 4; the H200 toy's best structure): explicit OB 3 (code
# bits 13-16) so three 512-thread CTAs share an SM (<= 42 registers), NE and plain step order, VE / VEE escapes
VE, VEE, OB3 = 1 << 23, 1 << 38, 3 << 13
for m, nb in ((1, 613), (8, 741)):
    for base in (nb, 101):
        for esc in (VE, VEE + VE):
            c = esc + base + OB3
            add[('qkv_gate', m)].append(('rd', 1, 1, 16, 2, c))
            rdx.add(f'RDX(1, 1, 16, 2, 4, {c})')
    for esc in (VE, VEE + VE):   # plain-step 8-warp twins
        c = esc + 101
        if ('rd', 1, 1, 8, 2, c) not in add[('qkv_gate', m)]:
            add[('qkv_gate', m)].append(('rd', 1, 1, 8, 2, c))
            rdx.add(f'RDX(1, 1, 8, 2, 8, {c})')
add[('unpooler', 1)] = [('rd', 1, 2, 8, 4, 274890489957), ('rd', 1, 2, 8, 4, 8388709)]
old = '#define RD_XLIST '
assert src.count(old) == 1
src = src.replace(old, old + ' '.join(sorted(rdx)) + ' ', 1)
k = src.index("\nCANDS = {")
e = src.index("\n}\n", k)
for key, v in add.items():
    have = [tuple(c) for c in cd[key]]
    cd[key] = list(cd[key]) + [tuple(c) for c in v if tuple(c) not in have]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k + 1] + "\n".join(lines) + src[e + 2:]
open('scratch/runs31/sub_v114qs2.py', 'w').write(src)
print(len(src), {k: [c[5] for c in v] for k, v in add.items()}, len(rdx), 'new RDX')
