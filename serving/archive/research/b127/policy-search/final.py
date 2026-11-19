"""final table: key rules, held-out by record half, v (ii); first-50 CIs included."""
import pickle, numpy as np, common as C, seqeval as E
import families as Fm
L = []
def run(label, mk, grid):
    fits, fa, res = E.eval_static(mk, grid, label)
    L.append(E.report(label, fits, fa, res))
def ref(label, fn):
    res = {k: U.run(E.accf_static(fn))[0] for k, U in E.SETS.items()}
    L.append(E.report(label, {0: '-', 1: '-'}, '-', res))
ref('(i) union', lambda t: t['u_union'])
ref('hindsight walk|chain (m>=3)', lambda t: Fm.live(t) & (t['d'] > 0))
run('A0 consensus veto on armed subs too', lambda: (lambda t: (Fm.C_gate(t) & ~Fm.cls_split(t)) | Fm.fork_cons(t)), [()])
for fe, cl in (('dE', 'agree'), ('Ec', 'agree'), ('nagree_past', 'all'), ('frac_agree', 'agree'), ('g3', 'agree'), ('ma', 'agree'), ('mext', 'agree')):
    run(f'ADD {cl} {fe}>x', lambda x, fe=fe, cl=cl: (lambda t: Fm.ii(t) | (Fm.live(t) & (t['ma'] >= 5) & Fm.CLS[cl](t) & (t[fe] > x))), Fm.qgrid(fe, cl) + [(1e9,)])
run('VETO uniq dist<x', lambda x: (lambda t: Fm.ii(t) & ~(Fm.cls_uniq(t) & (t['dist'] < x))), Fm.qgrid('dist', 'uniq') + [(-1e9,)])
run('VETO split lc3<x (chain path lattice p, 3 slots)', lambda x: (lambda t: Fm.ii(t) & ~(Fm.cls_split(t) & (t['lc3'] < x))), Fm.qgrid('lc3', 'split') + [(-1e9,)])
open('/home/ubuntu/okc-work/serving/research/b127/policy-search/final.txt', 'w').write('\n'.join(L) + '\n')
