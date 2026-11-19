"""multi-key consensus: the latest occurrence of a SHORTER suffix (n = 3..12) is often more recent than the chosen
(longest) match; does its continuation (agreeing with the chain, or with the walk, past the fork) separate?"""
import numpy as np, common as C, seqeval as E
import families as Fm
from chooser_grid import prev_occurrence
from build import cont

NS = (3, 4, 6, 8, 12)
for r in E.P + E.F:
    t = r['_tab']; seq = r['seq']; pos = r['pos']
    prev = prev_occurrence(seq)
    N = len(pos)
    for n in NS:
        gn = np.full(N, -1); hn = np.full(N, -1); same = np.zeros(N, dtype=int)
        p = prev[n][pos]
        for k in range(N):
            a = int(t['a'][k])
            if t['m'][k] < 3 or a >= 7 or t['m'][k] < n or p[k] < 0:
                continue
            i1 = int(pos[k]) - int(t['dist'][k])
            if int(p[k]) == i1:
                same[k] = 1; gn[k] = 7; hn[k] = a; continue
            c = cont(seq, int(p[k]), int(pos[k]))
            ch = r['ch'][k]; dr = None
            g = 0
            while g < 7 and c[g] == ch[g]:
                g += 1
            gn[k] = g
        t[f'g_{n}'] = np.where(gn >= 0, gn - t['a'], -9)   # >0: agrees with the chain past the fork
        t[f'same_{n}'] = same
L = []
def run(label, mk, grid):
    fits, fa, res = E.eval_static(mk, grid, label)
    L.append(E.report(label, fits, fa, res))
for n in NS:
    # disagreement of the more recent short-key occurrence at or before the fork -> veto; agreement past the fork -> add
    run(f'MK veto if recent {n}-gram occ splits at/before fork (pf>=x)', lambda x, n=n: (lambda t: Fm.ii(t) & ~((t[f'g_{n}'] <= 0) & (t[f'g_{n}'] > -9) & (t[f'same_{n}'] == 0) & (t['pf'] >= x))),
        [(x,) for x in (0.0, 0.3, 0.5, 0.7, 0.9, 1.01)])
    run(f'MK add if recent {n}-gram occ agrees past fork (pf<x)', lambda x, n=n: (lambda t: Fm.ii(t) | (Fm.live(t) & (t['ma'] >= 5) & (t[f'g_{n}'] > 0) & (t[f'same_{n}'] == 0) & (t['pf'] < x))),
        [(x,) for x in (0.0, 0.9, 0.95, 0.99, 0.999, 1.01)])
# per-row view
import rows
T = rows.rows_of(E.SETS['span'])
for n in NS:
    v = np.concatenate([r['_tab'][f'g_{n}'][k0:k0 + nn] for r, kind, (k0, nn) in E.SETS['span'].units])
    s = np.concatenate([r['_tab'][f'same_{n}'][k0:k0 + nn] for r, kind, (k0, nn) in E.SETS['span'].units])
    lv = T['live']; u = T['u_cons']; d = T['d']
    for lab, sel in (('recent occ differs, splits <= fork', lv & (s == 0) & (v <= 0) & (v > -9)), ('recent occ differs, agrees past fork', lv & (s == 0) & (v > 0))):
        print(f'span rows n={n} {lab}: subs n {int((sel&u).sum())} net {int(d[sel&u].sum())} | kept n {int((sel&~u).sum())} chain better {int((sel&~u&(d>0)).sum())} walk better {int((sel&~u&(d<0)).sum())} net {int(d[sel&~u].sum())}')
open('/home/ubuntu/okc-work/serving/research/b127/policy-search/multikey.txt', 'w').write('\n'.join(L) + '\n')
