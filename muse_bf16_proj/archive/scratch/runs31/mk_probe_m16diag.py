# Build scratch/runs31/probe_m16diag.py = sub_v114b + same-run timing of the m=16 rd picks vs their no-x (code bit 26 ->
# OPT 512, AB_NOX) and escape-free (code bit 27 -> OPT 1024) diagnostic twins ([diag] lines; the tuner rejects the
# inexact twins, the hook times them). pooler / qkv / o / unpooler(rd) at m=16, pooler / qkv at m=8.
import ast
src = open('scratch/runs31/sub_v114b.py').read()
src = src.replace('load_inline("muse_proj_v114b"', 'load_inline("muse_proj_m16diag"', 1)
assert 'muse_proj_m16diag' in src
NOX, NOESC = 1 << 26, 1 << 27
picks = {('pooler', 16): ('rd', 2, 2, 8, 1, 8388721, 16), ('qkv_gate', 16): ('rd', 2, 1, 4, 4, 274886345827, 8),
         ('o', 16): ('rd', 2, 4, 4, 1, 274886299745, 4), ('unpooler', 16): ('rd', 2, 2, 4, 1, 274886295601, 16),
         ('pooler', 8): ('rd', 1, 1, 16, 1, 274886297829, 8), ('qkv_gate', 8): ('rd', 1, 1, 16, 1, 274886296293, 8)}
k = src.index("\nCANDS = {")
e = src.index("\n}\n", k)
cd = ast.literal_eval(src[k + len("\nCANDS = "):e + 2])
rdx, diag = set(), []
for (layer, m), p in picks.items():
    base = p[:6]
    tw = []
    for bit in (NOX, NOESC):
        c = ('rd',) + p[1:5] + (p[5] + bit,)
        tw.append(c)
        rdx.add(f'RDX({p[1]}, {p[2]}, {p[3]}, {p[4]}, {p[6]}, {p[5] + bit})')
        if c not in cd[(layer, m)]:
            cd[(layer, m)] = list(cd[(layer, m)]) + [c]
    if base not in cd[(layer, m)]:
        cd[(layer, m)] = list(cd[(layer, m)]) + [base]
    diag.append((layer, m, base, tw))
src = src.replace('#define RD_XLIST ', '#define RD_XLIST ' + ' '.join(sorted(rdx)) + ' ', 1)
k = src.index("\nCANDS = {")
e = src.index("\n}\n", k)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k + 1] + "\n".join(lines) + src[e + 2:]
HOOK = r'''
M16_DIAG = ''' + repr(diag) + r'''


def _m16_diag(st, weights):
    """[diag] H200: same-run time of an rd candidate vs its no-x and escape-free twins (inexact diagnostics)."""
    dev = weights["qkv_gate"].device
    for (layer, m, base, tw) in M16_DIAG:
        try:
            N, K = weights[layer].shape
            n = 1024 if (layer == "unpooler" and m <= 8) else N
            x = torch.randn(m, K, device=dev).to(torch.bfloat16)
            outs = [torch.empty(m, n, device=dev, dtype=torch.bfloat16) for _ in range(3)]
            chs = [base] + list(tw)
            gs = [_graph(lambda ch=ch, o=o: _run(st, layer, ch, x, o)) for ch, o in zip(chs, outs)]
            ts = _time(gs, reps=301)
            pk = st["choice"].get((layer, m))
            print(f"[diag] {layer} m={m}: {base} {ts[0] * 1e3:.2f} | no-x {ts[1] * 1e3:.2f} ({(ts[1] - ts[0]) * 1e3:+.2f}) | escape-free {ts[2] * 1e3:.2f} ({(ts[2] - ts[0]) * 1e3:+.2f}) | pick {pk}", flush=True)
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
        _m16_diag(st, weights)
    except Exception as _e:
        print(f"[diag] failed: {str(_e)[:120]}", flush=True)
    return st
''')
open('scratch/runs31/probe_m16diag.py', 'w').write(src)
print(len(src), len(rdx), 'new RDX')
