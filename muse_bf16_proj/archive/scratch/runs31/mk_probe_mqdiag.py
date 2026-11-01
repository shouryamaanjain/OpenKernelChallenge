# Build scratch/runs31/probe_mqdiag.py = sub_v118 + same-run timing of the mq picks (pooler m=32, unpooler m=16) vs their
# escape-free (ABL 256 -> 0) and no-x (ABL | 2) diagnostic twins ([diag] lines; the twins are inexact, so they are NOT in
# CANDS: the hook times them after the tuner). Question: do mq's escape patches cost ~1 us like rd's at unpooler m=16?
import ast
src = open('scratch/runs31/sub_v118s.py').read()
src = src.replace('load_inline("muse_proj_v118s"', 'load_inline("muse_proj_mqdiag"', 1)
assert 'muse_proj_mqdiag' in src
picks = {('pooler', 32): ('mq', 4, 1, 8, 2, 8, 1, 256), ('unpooler', 16): ('mq', 2, 2, 6, 2, 6, 1, 256),
         ('pooler', 16): ('mq', 2, 2, 6, 2, 6, 1, 256)}
k = src.index("\nCANDS = {"); e = src.index("\n}\n", k)
cd = ast.literal_eval(src[k + len("\nCANDS = "):e + 2])
xs, diag = set(), []
for (layer, m), p in picks.items():
    tw = [p[:7] + (p[7] & ~256,), p[:7] + (p[7] | 2,)]
    for c in [p] + tw:
        xs.add(f"X({c[1]}, {c[2]}, {c[3]}, {c[4]}, {c[5]}, {c[6]}, {c[7]}, 1)")
    diag.append((layer, m, p, tw))
i = src.index("#define MQ_LIST(X) ")
j = src.index("\n", i)
have = src[i:j]
add = [x for x in sorted(xs) if x not in have]
src = src[:j] + " " + " ".join(add) + src[j:]
HOOK = r'''
MQ_DIAG = ''' + repr(diag) + r'''


def _mq_diag(st, weights):
    """[diag] H200: same-run time of an mq candidate vs its escape-free and no-x twins (inexact diagnostics)."""
    dev = weights["qkv_gate"].device
    for (layer, m, base, tw) in MQ_DIAG:
        try:
            N, K = weights[layer].shape
            x = torch.randn(m, K, device=dev).to(torch.bfloat16)
            outs = [torch.empty(m, N, device=dev, dtype=torch.bfloat16) for _ in range(3)]
            chs = [base] + list(tw)
            for ch in tw:   # the twins share the base plan (same units / records)
                st["plans"][(layer, ch)] = st["plans"][(layer, base)]
            gs = [_graph(lambda ch=ch, o=o: _run(st, layer, ch, x, o)) for ch, o in zip(chs, outs)]
            ts = _time(gs, reps=301)
            pk = st["choice"].get((layer, m))
            print(f"[diag] {layer} m={m}: {base} {ts[0] * 1e3:.2f} | escape-free {ts[1] * 1e3:.2f} ({(ts[1] - ts[0]) * 1e3:+.2f}) | no-x {ts[2] * 1e3:.2f} ({(ts[2] - ts[0]) * 1e3:+.2f}) | pick {pk}", flush=True)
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
        _mq_diag(st, weights)
    except Exception as _e:
        print(f"[diag] failed: {str(_e)[:120]}", flush=True)
    return st
''')
# pooler m=16 is not an mq shape in CANDS: add its plan by offering the base candidate to the tuner (exact) for the probe
cd[('pooler', 16)] = list(cd[('pooler', 16)]) + [picks[('pooler', 16)]]
k = src.index("\nCANDS = {"); e = src.index("\n}\n", k)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k + 1] + "\n".join(lines) + src[e + 2:]
open('scratch/runs31/probe_mqdiag.py', 'w').write(src)
print(len(src), add)
