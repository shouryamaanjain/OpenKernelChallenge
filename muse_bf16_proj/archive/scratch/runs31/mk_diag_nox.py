# [diag] nox H200: what do the x loads cost the m=16 / 32 rd picks? For each base (an rd candidate already in CANDS, so
# its plan exists) prepare() times, in the same run, the base, its plain twin (UN2 / LEAN off: AB_NOX disables LEAN) and
# the plain twin with code bit 26 (AB_NOX: x fragments replaced by constants, WRONG output, timing only). The twins
# are NOT in CANDS (never picked); they only get RDX instantiations and borrowed plans.
#   python3 scratch/runs31/mk_diag_nox.py <src.py> <dst.py> <module>
import re, sys, ast
SRC, DST, MOD = sys.argv[1:4]
src = open(SRC).read()
UN2, LEAN, NOX = 1 << 52, 1 << 53, 1 << 26
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
WANT = [('o', 32, (4, 1, 4, 1)), ('o', 16, (2, 4, 4, 1)), ('qkv_gate', 16, None), ('pooler', 16, None), ('unpooler', 16, None)]
BASES = []
for layer, m, st_ in WANT:
    rds = [c for c in cd[(layer, m)] if c[0] == 'rd' and len(c) > 5 and (st_ is None or tuple(c[1:5]) == st_)
           and not (c[5] >> 24) & 1 and not (c[5] >> 58) & 1]
    assert rds, (layer, m)
    BASES.append((layer, m, rds[0]))
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {(tuple(e[:4]), int(e[5])): e for e in ents}
newe = []
for layer, m, c in BASES:
    b = have.get((tuple(str(v) for v in c[1:5]), c[5]))
    assert b, ('no RDX for', c)
    plain = c[5] & ~(UN2 | LEAN)
    for code in (plain, plain | NOX):
        e_ = f'RDX({b[0]}, {b[1]}, {b[2]}, {b[3]}, {b[4]}, {code})'
        if e_ not in newe and (tuple(b[:4]), code) not in have:
            newe.append(e_)
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(newe), 1)
HOOK = r'''
NOX_DIAG = ''' + repr(BASES) + r'''


def _nox_diag(st, weights):
    """[diag] nox H200: base vs plain (no UN2 / LEAN) vs plain + AB_NOX (x loads replaced by constants; wrong output)."""
    dev = weights["qkv_gate"].device
    for (layer, m, base) in NOX_DIAG:
        try:
            N, K = weights[layer].shape
            plain = base[:5] + (base[5] & ~((1 << 52) | (1 << 53)),)
            nox = plain[:5] + (plain[5] | (1 << 26),)
            chs = [base, plain, nox]
            for c in chs[1:]:
                st["plans"][(layer, c)] = st["plans"][(layer, base)]
            x = torch.randn(m, K, device=dev).to(torch.bfloat16)
            outs = [torch.empty(m, N, device=dev, dtype=torch.bfloat16) for _ in chs]
            for c, o in zip(chs, outs):
                _run(st, layer, c, x, o)
            torch.cuda.synchronize()
            gs = [_graph(lambda ch=ch, o=o: _run(st, layer, ch, x, o)) for ch, o in zip(chs, outs)]
            ts = _time(gs, reps=401)
            print(f"[diag] nox {layer} m={m}: {base} {ts[0] * 1e3:.2f} | plain {(ts[1] - ts[0]) * 1e3:+.2f} | plain no-x "
                  f"{(ts[2] - ts[0]) * 1e3:+.2f} (x cost {(ts[1] - ts[2]) * 1e3:+.2f}) | plain exact {torch.equal(outs[0], outs[1])} | "
                  f"pick {st['choice'].get((layer, m))}", flush=True)
            del gs
        except Exception as e_:
            print(f"[diag] nox {layer} m={m} failed: {str(e_)[:160]}", flush=True)

'''
i = src.index('\ndef prepare(')
src = src[:i] + '\n' + HOOK + src[i:]
old = '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    return st
'''
assert src.count(old) == 1, src.count(old)
src = src.replace(old, '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    try:
        _nox_diag(st, weights)
    except Exception as _e:
        print(f"[diag] nox failed: {str(_e)[:120]}", flush=True)
    return st
''')
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes; bases', BASES, '; RDX +', len(newe))
