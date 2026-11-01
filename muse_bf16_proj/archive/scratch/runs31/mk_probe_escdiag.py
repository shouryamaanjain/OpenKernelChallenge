# Build scratch/runs31/probe_escdiag.py = sub_v126 + [diag] of the escape cost left in tonight's trimmed rd picks: each
# pick vs its escape-free twin (code bit 27 -> OPT 1024: no VE correction, inexact by design; out of CANDS).
import re
SRC, DST, MOD = 'scratch/runs31/sub_v126.py', 'scratch/runs31/probe_escdiag.py', 'muse_proj_escdiag'
src = open(SRC).read()
NOE = 1 << 27
PICKS = {('pooler', 1): ('rd', 1, 1, 16, 1, 13511073768407781), ('pooler', 8): ('rd', 1, 1, 16, 1, 4503883103602917),
         ('pooler', 16): ('rd', 2, 2, 8, 1, 13519603573457009), ('qkv_gate', 1): ('rd', 1, 1, 16, 1, 4503599635759717),
         ('qkv_gate', 8): ('rd', 1, 1, 16, 1, 13511073768407781), ('qkv_gate', 16): ('rd', 2, 1, 4, 4, 9007474141086819),
         ('unpooler', 1): ('rd', 1, 2, 8, 4, 9007474145230949), ('unpooler', 8): ('rd', 1, 2, 8, 4, 274890489957),
         ('unpooler', 16): ('rd', 2, 2, 4, 1, 4503874513668145), ('o', 1): ('rd', 1, 2, 8, 1, 13511073772601573),
         ('o', 16): ('rd', 2, 4, 4, 1, 13511073768411233)}
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {(e[:4], int(e[5])): e for e in ents}
newe = []
for c in sorted(set(PICKS.values())):
    b = have.get((tuple(str(v) for v in c[1:5]), c[5]))
    assert b, ('no RDX for', c)
    e_ = f'RDX({b[0]}, {b[1]}, {b[2]}, {b[3]}, {b[4]}, {c[5] | NOE})'
    if e_ not in newe:
        newe.append(e_)
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(newe), 1)
HOOK = r'''
ESC_DIAG = ''' + repr(sorted((k[0], k[1], v) for k, v in PICKS.items())) + r'''


def _esc_diag(st, weights):
    """[diag] H200: escape cost left in the trimmed rd picks (pick vs escape-free twin, inexact)."""
    dev = weights["qkv_gate"].device
    for (layer, m, base) in ESC_DIAG:
        try:
            N, K = weights[layer].shape
            sliced = layer == "unpooler" and m <= 8
            n = 1024 if sliced else N
            lk = layer + ("_s" if sliced else "")
            tw = base[:5] + (base[5] | ''' + str(NOE) + r''',)
            st["plans"][(lk, tw)] = st["plans"][(lk, base)]
            chs = [base, tw]
            x = torch.randn(m, K, device=dev).to(torch.bfloat16)
            outs = [torch.empty(m, n, device=dev, dtype=torch.bfloat16) for _ in chs]
            gs = [_graph(lambda ch=ch, o=o: _run(st, layer, ch, x, o)) for ch, o in zip(chs, outs)]
            ts = _time(gs, reps=401)
            pk = st["choice"].get((layer, m))
            print(f"[diag] {layer} m={m}: {base} {ts[0] * 1e3:.2f} | escape-free {(ts[1] - ts[0]) * 1e3:+.2f} | pick {pk}", flush=True)
            del gs
        except Exception as e_:
            print(f"[diag] {layer} m={m} failed: {str(e_)[:160]}", flush=True)

'''
i = src.index('\ndef prepare(')
src = src[:i] + '\n' + HOOK + src[i:]
old = '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    return st
'''
assert src.count(old) == 1
src = src.replace(old, '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    try:
        _esc_diag(st, weights)
    except Exception as _e:
        print(f"[diag] failed: {str(_e)[:120]}", flush=True)
    return st
''')
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src), 'RDX +', len(newe))
