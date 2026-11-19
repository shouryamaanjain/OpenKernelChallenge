"""is (ii) itself held-out robust? fit the consensus cutoffs (agree, split, unique) by record half, test v the union (i)."""
import numpy as np, common as C, seqeval as E
import families as Fm
L = []
grid = [(a, d, u) for a in (0.95, 0.99, 0.999, 2.0) for d in (0.5, 0.8, 0.95) for u in (0.9, 0.95, 0.99)]
def mk(ta, td, tu):
    return lambda t: Fm.C_gate(t) | Fm.fork_cons(t, ta=ta, td=td, tu=tu)
fits, fa, res = E.eval_static(mk, grid, 'x')
for k in E.SETS:
    S = res[k]; B = E.UNION[k]
    lo, hi = C.boot(S, B)
    print(f'(ii) cutoffs fitted by half (A {fits[0]}, B {fits[1]}, all {fa}) v union (i): {k} {C.gain_v(S, B):+.2f}% [{lo:+.2f},{hi:+.2f}] ({int(S.sum())} v {int(B.sum())})')
for k in E.SETS:
    S = E.BASE[k]; B = E.UNION[k]; lo, hi = C.boot(S, B)
    print(f'(ii) fixed 0.999/0.5/0.95 v union (i): {k} {C.gain_v(S, B):+.2f}% [{lo:+.2f},{hi:+.2f}]')
