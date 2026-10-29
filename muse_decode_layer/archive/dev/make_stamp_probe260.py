"""H200 per-CTA stamp probe: a stamped layer build (dev/build_stamps.py) + a probe at the end of prepare() that, for
each scored shape (judge-style synthetic inputs as make_tl.py), replays the captured layer with a cold L2 and prints
per launch: CTAs, entry min / med / max and exit min / med / max (us after the layer's first CTA entry), median of
5 replays per statistic. Lines start with 'ST'. usage: python make_stamp_probe.py stamped_layer.py out.py"""
import re, sys
SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
tl = open("/home/ubuntu/okc-work/muse_decode_layer/dev/make_tl.py").read()
probe = tl[tl.index("PROBE = r'''") + len("PROBE = r'''"):tl.index("'''\ni = s.index")]
# reuse make_tl's input generation; replace the profiler part with event reads
k0 = probe.index("            for _ in range(3):\n                flush.sum(); g.replay()")
k1 = probe.index("            del g, kc, vc, data")
stamp = r'''            import statistics as _stt
            _NM = {"pj": ["qkv_pj"], "uk": ["qkv"], "at": ["attn", "attn8g", "attn8g3", "attn8q"], "mn": ["wgemm", "wgemmc", "bnd4", "moeprep", "bnd5", "opk", "mpabs"],
                   "m8": ["moe8", "moe8c"], "mo": ["moe"]}
            _buf = torch.zeros(65536 * 4, dtype=torch.int64)
            def _mods():
                out = [("uk", _uk_mod()), ("at", _attn_mod()), ("mn", _load())] + ([("pj", _proj_mod())] if "pj_events" in PJ_CPP else [])
                out += [("mo", b) for b in list(_moe_builds.values())] + [("m8", b) for b in list(_m8_builds.values())]
                return out
            def _read():
                ev = []
                for p_, mod_ in _mods():
                    fn_ = getattr(mod_, p_ + "_events", None)
                    if fn_ is None:
                        continue
                    fn_(_buf)
                    v_ = _buf.view(65536, 4)
                    n_ = int((v_[:, 0] > 0).sum())
                    for row in v_[:n_].tolist():
                        ev.append((p_, int(row[2]), int(row[0]), int(row[1])))
                return ev
            for _ in range(3):
                flush.sum(); g.replay()
            torch.cuda.synchronize()
            _read()
            reps = []
            for _ in range(5):
                flush.sum(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
                ev = _read()
                t0_ = min(e[2] for e in ev)
                groups = {}
                for p_, kid, a_, b_ in ev:
                    groups.setdefault((p_, kid), []).append((a_ - t0_, b_ - t0_))
                launches = []
                for key, lst in groups.items():
                    lst.sort()
                    cur = [lst[0]]
                    for e in lst[1:]:
                        if e[0] - cur[-1][0] > 3000 and e[0] > max(x[1] for x in cur):
                            launches.append((key, cur)); cur = [e]
                        else:
                            cur.append(e)
                    launches.append((key, cur))
                launches.sort(key=lambda L: min(x[0] for x in L[1]))
                stats = []
                for (p_, kid), LL_ in launches:   # (not L: the shape loop's q_len)
                    en = sorted(x[0] / 1e3 for x in LL_); ex = sorted(x[1] / 1e3 for x in LL_); n_ = len(LL_)
                    qq = lambda v, f: v[min(n_ - 1, int(f * n_))]
                    stats.append((_NM[p_][min(kid, len(_NM[p_]) - 1)], n_, qq(en, 0), qq(en, .5), qq(en, 1), qq(ex, 0), qq(ex, .5), qq(ex, 1)))
                reps.append(stats)
            nk = min(len(r) for r in reps)
            for i in range(nk):
                col = [r[i] for r in reps if len(r) > i]
                med = [_stt.median(c[j] for c in col) for j in range(2, 8)]
                print(f"ST {lname:3s} {layer:7s} {col[0][0]:8s} {col[0][1]:4d} | entry {med[0]:7.2f} {med[1]:7.2f} {med[2]:7.2f} | exit {med[3]:7.2f} {med[4]:7.2f} {med[5]:7.2f}", flush=True)
'''
probe = probe[:k0] + stamp + probe[k1:]
probe = probe.replace("def _tl_probe(st):", "def _st_probe(st):").replace('print(f"TL done', 'print(f"ST done')
i = s.index("\n\ndef _unpermute_quads(")
s = s[:i] + probe + s[i:]
old = "    _lt_tune(st, dev)\n    return st\n"
assert s.count(old) == 1
s = s.replace(old, "    _lt_tune(st, dev)\n    try:\n        _st_probe(st)\n    except Exception as _e:\n        import traceback\n        print('ST failed:', repr(_e), traceback.format_exc()[-2000:], flush=True)\n    return st\n")
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
