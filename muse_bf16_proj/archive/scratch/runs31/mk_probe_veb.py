# Build scratch/runs31/probe_veb.py = sub_v118u + wqxp (src/wqx_px2.cu) candidates:
#   pooler m=128: PL (ABL 134616576) and PL + VEB (134624768) at R0 skews 1 / 2 / 3 (exact, in CANDS next to lt)
#   unpooler m=128: wqxp S=2 base (134615040) and VEB (134623232), skew 0 (exact, in CANDS next to wqx)
# + [diag] lines (inexact twins, NOT in CANDS, timed after the tuner): escape-free (ABL | 256) and no-x (ABL | 2) twins
# of the wqx unpooler pick, the wqxp PL skew-2 pooler candidate and the mq picks (pooler m=32, unpooler m=16).
# Question for the H200: does VEB (escape x gathered by cp.async into the idle receive area, post-loop batched
# correction, no in-loop patch) recover the ~1 us that in-loop escape handling costs the m=128 RS loop?
import ast, subprocess, sys
B, P, V = 134615040, 134616576, 8192
spec = ";".join([f"pooler:128:4:3:4:{P}:{k}" for k in (1, 2, 3)] + [f"pooler:128:4:3:4:{P + V}:{k}" for k in (1, 2, 3)]
                + [f"unpooler:128:4:3:2:{B}:0", f"unpooler:128:4:3:2:{B + V}:0"])
subprocess.run([sys.executable, "scratch/a2a/swap_wqxp2.py", "scratch/runs31/sub_v118u.py", "scratch/runs31/probe_veb.py",
                "pveb", spec], check=True)
src = open('scratch/runs31/probe_veb.py').read()
src = src.replace('load_inline("muse_proj_v118upveb"', 'load_inline("muse_proj_pveb1"', 1)
assert 'muse_proj_pveb1' in src
# diag twins: instantiations only (not CANDS)
mqp = {('pooler', 32): ('mq', 4, 1, 8, 2, 8, 1, 256), ('unpooler', 16): ('mq', 2, 2, 6, 2, 6, 1, 256)}
diag = []
xs = set()
for (layer, m), p in mqp.items():
    tw = [p[:7] + (p[7] & ~256,), p[:7] + (p[7] | 2,)]
    for c in [p] + tw:
        xs.add(f"X({c[1]}, {c[2]}, {c[3]}, {c[4]}, {c[5]}, {c[6]}, {c[7]}, 1)")
    diag.append((layer, m, p, tw))
i = src.index("#define MQ_LIST(X) "); j = src.index("\n", i)
have = src[i:j]
src = src[:j] + " " + " ".join(x for x in sorted(xs) if x not in have) + src[j:]
wq = ('wqx', 4, 3, 2, B)
diag.insert(0, ('unpooler', 128, wq, [wq[:4] + (B | 256,), wq[:4] + (B | 2,)]))
pl = ('wqxp', 4, 3, 4, P, 2)
diag.insert(1, ('pooler', 128, pl, [('wqxp', 4, 3, 4, P | 256, 2), ('wqxp', 4, 3, 4, P | 2, 2)]))
i = src.index("#define WQX_LIST(X) "); j = src.index("\n", i)
src = src[:j] + f" X(4, 3, 2, {B | 256}) X(4, 3, 2, {B | 2})" + src[j:]
i = src.index("#define WQXP_LIST(X) "); j = src.index("\n", i)
src = src[:j] + f" X(4, 3, 4, {P | 256}) X(4, 3, 4, {P | 2})" + src[j:]
hook = """
MQ_DIAG = """ + repr(diag) + r"""


def _mq_diag(st, weights):
    # [diag] H200: same-run time of a candidate vs its escape-free and no-x twins (inexact diagnostics)
    dev = weights["qkv_gate"].device
    for (layer, m, base, tw) in MQ_DIAG:
        try:
            N, K = weights[layer].shape
            x = torch.randn(m, K, device=dev).to(torch.bfloat16)
            outs = [torch.empty(m, N, device=dev, dtype=torch.bfloat16) for _ in range(3)]
            chs = [base] + list(tw)
            if (layer, base) not in st["plans"]:
                print(f"[diag] {layer} m={m}: {base} has no plan here", flush=True)
                continue
            for ch in tw:   # the twins share the base plan (same units / records)
                st["plans"][(layer, ch)] = st["plans"][(layer, base)]
            gs = [_graph(lambda ch=ch, o=o: _run(st, layer, ch, x, o)) for ch, o in zip(chs, outs)]
            ts = _time(gs, reps=301)
            pk = st["choice"].get((layer, m))
            print(f"[diag] {layer} m={m}: {base} {ts[0] * 1e3:.2f} | escape-free {ts[1] * 1e3:.2f} ({(ts[1] - ts[0]) * 1e3:+.2f}) | no-x {ts[2] * 1e3:.2f} ({(ts[2] - ts[0]) * 1e3:+.2f}) | pick {pk}", flush=True)
            del gs
        except Exception as e_:
            print(f"[diag] {layer} m={m} failed: {str(e_)[:160]}", flush=True)

"""
i = src.index('\ndef prepare(')
src = src[:i] + '\n' + hook + src[i:]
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
open('scratch/runs31/probe_veb.py', 'w').write(src)
print(len(src), "bytes")
