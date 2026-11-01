# Build <dst> = <src> (sub_v119vf: VEF = VE pass before the main loop) + VEH (rd code bit 48, host only): the warp's
# VE escape records live in the SAME allocation as its weight stream, as a block right before the units (contiguous),
# instead of a separate tensor. VEF lost on the H100 because the separately allocated records were served late (DRAM
# row hits of the weight stream first); at the stream head they should come in the first wave, so the pre-loop VE pass
# (records + VEP x gather + correction mma) could hide entirely inside the wait for the first units.
# Candidates: VEH twins of the VEE picks (with and without VEF) at o m=1/8, unpooler m=1/8, qkv / pooler m=1/8.
#   python3 scratch/runs31/mk_sub_v119vh.py scratch/runs31/sub_v119vf.py scratch/runs31/sub_v119vh.py muse_proj_v119vh
import re, sys
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()
n0 = len(src)
VF, VH = 1 << 45, 1 << 48

def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)

# 1. plan: VEH -> combined [records | units] buffer, views kept in st["veh"][key]
sub1('''                          st["plans"][key] = plan_rd_ve(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_, by_unit=bool((ch[5] >> 43) & 1)).to(dev)''',
'''                          st["plans"][key] = plan_rd_ve(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_, by_unit=bool((ch[5] >> 43) & 1)).to(dev)
                          if (ch[5] >> 48) & 1:   # VEH: records block right before the units, one allocation
                              rec_ = st["plans"][key].contiguous().view(torch.uint8).flatten()
                              assert rec_.numel() % 128 == 0
                              buf_ = torch.cat([rec_, st[uk].flatten()]).contiguous()
                              st.setdefault("veh", {})[key] = (buf_[rec_.numel():], buf_[:rec_.numel()].view(torch.int32), buf_)''')
# 2. dispatch: VEH candidates use the combined buffer's views; bit 48 is host only
sub1('''        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "")], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)''',
'''        if (d9 >> 48) & 1:   # VEH: [records | units] in one allocation
            uv_, ev_, _ = st["veh"][(layer + ("_s" if sliced else ""), ch)]
            ext.rd_run(uv_, x, out, ev_, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9 & ~(1 << 48))
            return
        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "")], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)''')

# 3. candidates: VEH twins (code | VH and code | VF | VH) of the plain-VE VEE picks (no VEI / VS / SWE)
n_add = 0
for key in ["'o', 1", "'o', 8", "'unpooler', 1", "'unpooler', 8", "'qkv_gate', 1", "'qkv_gate', 8", "'pooler', 1", "'pooler', 8"]:
    m_ = re.search(r"^    \(" + re.escape(key) + r"\): \[(.*)\],$", src, re.M)
    cands = eval('[' + m_.group(1) + ']')
    add = []
    for c in cands:
        code = c[5] if c[0] == 'rd' and len(c) > 5 else 0
        if (code >> 38) & 1 and (code >> 23) & 1 and not (code >> 45) & 1 and not (code >> 33) & 1 and not (code >> 37) & 1 and not (code >> 43) & 1:
            for tw in (c[:5] + (code | VH,), c[:5] + (code | VF | VH,)):
                if tw not in cands and tw not in add:
                    add.append(tw)
    n_add += len(add)
    src = src.replace(m_.group(0), '    (' + key + '): [' + ', '.join(repr(x) for x in cands + add) + '],', 1)
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, n0, len(src), 'twins', n_add)
