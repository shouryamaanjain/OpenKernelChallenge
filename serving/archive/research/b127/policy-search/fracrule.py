"""consensus over ALL earlier occurrences (fraction agreeing with the chain past the fork) in place of the two-latest
consensus: fork cutoff 0.999 if frac >= c1, 0.5 if frac < c1, 0.95 if unique; armed subs vetoed when frac < c2."""
import numpy as np, common as C, seqeval as E
import families as Fm
L = []
def mk(c1, c2):
    def f(t):
        fr = t['frac_agree']; uq = t['nocc'] <= 1
        tau = np.where(uq, 0.95, np.where(fr >= c1, 0.999, 0.5))
        fk = Fm.live(t) & (t['ma'] >= 5) & (t['pf'] < tau)
        arm = Fm.C_gate(t) & (uq | (fr >= c2))
        return arm | fk
    return f
grid = [(a, b) for a in (0.2, 0.34, 0.5, 0.67, 0.8, 0.9, 1.0) for b in (-1, 0.2, 0.34, 0.5)]
fits, fa, res = E.eval_static(mk, grid, 'x')
L.append(E.report('FRAC consensus (c1 fork, c2 armed veto)', fits, fa, res))
def mk1(c1):
    return mk(c1, -1)
fits, fa, res = E.eval_static(mk1, [(a,) for a in (0.2, 0.34, 0.5, 0.67, 0.8, 0.9, 1.0)], 'x')
L.append(E.report('FRAC consensus (c1 only)', fits, fa, res))
open(f'/home/ubuntu/okc-work/serving/research/b127/policy-search/fracrule_{C.SPAN_MODE}.txt', 'w').write('\n'.join(L) + '\n')
