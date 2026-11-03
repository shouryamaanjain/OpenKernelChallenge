# probe_m32diag = sub_v149 + an H200 [diag] hook timing the m=32 picks against their ablation twins in the same run
# (301 interleaved reps): what caps the m=32 TMA-ring kernels at ~33 GB/s per CTA on the H200?
#   wq unpooler (32,1,1,12,12, DP 1, KQ 4): abl 1 no wgmma | 4 fake decode | 2|8 no x / W data
#   mq pooler (4,1,8,2,8, ILV 1, 256): abl +1 no mma | +2 no x | +8 no W
# The twins are NOT in CANDS (the tuner never sees them); they reuse their base candidate's plan. Diagnostics only:
# this file is a CHECK probe, never a scored build.
#   python3 scratch/runs34/mk_probe_m32diag.py
import re
SRC, DST, MOD = 'scratch/runs34/sub_v149.py', 'scratch/runs34/probe_m32diag.py', 'muse_proj_m32diag'
s = open(SRC).read()
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
# host: wq ablation (tuple field 10) into the low 16 bits of abl_dp (all scored candidates have field 10 = 0 / absent)
old = "((ch[13] if len(ch) > 13 else 0) << 35))\n        return\n"
assert s.count(old) == 1, s.count(old)
s = s.replace(old, "((ch[13] if len(ch) > 13 else 0) << 35) | (ch[10] if len(ch) > 10 else 0))\n        return\n")
# instantiations
WQ_AB = [1, 4, 10]
inst_wq = " ".join(f"WQLA(32, 1, 1, 12, 12, {a}, 1, 4)" for a in WQ_AB)
mark = "#define WQL(nt, nwg, cl, ws, xs, dp, kq) WQLA(nt, nwg, cl, ws, xs, 0, dp, kq)\n  WQ_LIST(WQL)\n"
assert s.count(mark) == 1
s = s.replace(mark, mark + "  " + inst_wq + "   // m32diag ablation twins\n")
MQ_AB = [257, 258, 264]
m_ = re.search(r"#define MQ_LIST\(X\) (X\(.*\))\n", s)
s = s.replace(m_.group(0), "#define MQ_LIST(X) " + m_.group(1) + " " + " ".join(f"X(4, 1, 8, 2, 8, 1, {a}, 1)" for a in MQ_AB) + "\n", 1)
DIAG = [('unpooler', 32, ('wq', 32, 1, 1, 12, 12, 1, 4, 1), [('wq', 32, 1, 1, 12, 12, 1, 4, 1, 0, a) for a in WQ_AB],
         ['no-wgmma', 'fake-decode', 'no-data']),
        ('pooler', 32, ('mq', 4, 1, 8, 2, 8, 1, 256), [('mq', 4, 1, 8, 2, 8, 1, a) for a in MQ_AB],
         ['no-mma', 'no-x', 'no-W'])]
HOOK = r'''
M32_DIAG = ''' + repr(DIAG) + r'''


def _m32_diag(st, weights):
    """[diag] H200: same-run time of an m=32 candidate vs its ablation twins (inexact diagnostics, never selectable)."""
    dev = weights["qkv_gate"].device
    for (layer, m, base, tw, names) in M32_DIAG:
        try:
            if (layer, base) not in st["plans"]:
                print(f"[diag] {layer} m={m}: base {base} has no plan", flush=True)
                continue
            for c in tw:
                st["plans"][(layer, c)] = st["plans"][(layer, base)]
            N, K = weights[layer].shape
            x = torch.randn(m, K, device=dev).to(torch.bfloat16)
            chs = [base] + list(tw)
            outs = [torch.empty(m, N, device=dev, dtype=torch.bfloat16) for _ in chs]
            gs = [_graph(lambda ch=ch, o=o: _run(st, layer, ch, x, o)) for ch, o in zip(chs, outs)]
            ts = _time(gs, reps=301)
            parts = " | ".join(f"{nm} {t * 1e3:.2f} ({(t - ts[0]) * 1e3:+.2f})" for nm, t in zip(names, ts[1:]))
            print(f"[diag] m32 {layer}: {base} {ts[0] * 1e3:.2f} | {parts}", flush=True)
            del gs
            for c in tw:
                st["plans"].pop((layer, c), None)
        except Exception as e_:
            print(f"[diag] m32 {layer} failed: {str(e_)[:160]}", flush=True)

'''
i = s.index('\ndef prepare(')
s = s[:i] + '\n' + HOOK + s[i:]
old = '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    return st
'''
assert s.count(old) == 1
s = s.replace(old, '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    try:
        _m32_diag(st, weights)
    except Exception as _e:
        print(f"[diag] failed: {str(_e)[:120]}", flush=True)
    return st
''')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes')
