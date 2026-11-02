# [diag] esc H200: what does escape handling still cost the current small-m rd picks? For each base (an rd candidate in
# CANDS, so its plan exists) prepare() times, in the same run, the base and its escape-free twin (code bit 27 = OPT 1024:
# no VE pass / records / patching, escapes decode to the window bottom: WRONG output, timing only; bits 24 BQ, 26, 37 SWE
# stripped since they need VE). The twins are NOT in CANDS (never picked); they only get RDX instantiations and borrow the
# base's plan.
#   python3 scratch/runs31/mk_diag_esc.py <src.py> <dst.py> <module> "layer:m:(cand)" [...]
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
src = open(SRC).read()
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
BASES = []
for spec in sys.argv[4:]:
    layer, m, tup = spec.split(':', 2)
    c = ast.literal_eval(tup)
    assert c in cd[(layer, int(m))], ('base not in CANDS', layer, m, c)
    BASES.append((layer, int(m), c))
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {(tuple(e[:4]), int(e[5])): e for e in ents}
STRIP = (1 << 24) | (1 << 26) | (1 << 37)
newe = []
for layer, m, c in BASES:
    b = have.get((tuple(str(v) for v in c[1:5]), c[5]))
    assert b, ('no RDX for', c)
    code = (c[5] & ~STRIP) | (1 << 27)
    e_ = f'RDX({b[0]}, {b[1]}, {b[2]}, {b[3]}, {b[4]}, {code})'
    if e_ not in newe and (tuple(b[:4]), code) not in have:
        newe.append(e_)
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(newe), 1)
HOOK = r'''
ESC_DIAG = ''' + repr(BASES) + r'''


def _esc_diag(st, weights):
    """[diag] esc H200: base vs its escape-free twin (code bit 27, BQ / SWE stripped; wrong output, timing only)."""
    dev = weights["qkv_gate"].device
    for (layer, m, base) in ESC_DIAG:
        try:
            N, K = weights[layer].shape
            n = 1024 if (layer == "unpooler" and m <= 8) else N
            ef = base[:5] + ((base[5] & ~((1 << 24) | (1 << 26) | (1 << 37))) | (1 << 27),)
            pk = layer + ("_s" if (layer == "unpooler" and m <= 8) else "")   # the unpooler slice's plans
            st["plans"][(pk, ef)] = st["plans"][(pk, base)]
            x = torch.randn(m, K, device=dev).to(torch.bfloat16)
            outs = [torch.empty(m, n, device=dev, dtype=torch.bfloat16) for _ in range(2)]
            for c, o in zip((base, ef), outs):
                _run(st, layer, c, x, o)
            torch.cuda.synchronize()
            gs = [_graph(lambda ch=ch, o=o: _run(st, layer, ch, x, o)) for ch, o in zip((base, ef), outs)]
            ts = _time(gs, reps=401)
            print(f"[diag] esc {layer} m={m}: {base[1:5]} {base[5]} {ts[0] * 1e3:.2f} | esc-free {(ts[1] - ts[0]) * 1e3:+.2f} | "
                  f"pick {st['choice'].get((layer, m))}", flush=True)
            del gs
        except Exception as e_:
            print(f"[diag] esc {layer} m={m} failed: {str(e_)[:160]}", flush=True)

'''
i = src.index('\ndef prepare(')
src = src[:i] + '\n' + HOOK + src[i:]
old = '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    return st
'''
if src.count(old) == 1:
    src = src.replace(old, '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    try:
        _esc_diag(st, weights)
    except Exception as _e:
        print(f"[diag] esc failed: {str(_e)[:120]}", flush=True)
    return st
''')
else:   # another diag hook already follows the [occ] block: chain after it
    old2 = '''        print(f"[diag] nox failed: {str(_e)[:120]}", flush=True)
    return st
'''
    assert src.count(old2) == 1, 'no hook point'
    src = src.replace(old2, '''        print(f"[diag] nox failed: {str(_e)[:120]}", flush=True)
    try:
        _esc_diag(st, weights)
    except Exception as _e:
        print(f"[diag] esc failed: {str(_e)[:120]}", flush=True)
    return st
''')
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes; bases', len(BASES), '; RDX +', len(newe))
