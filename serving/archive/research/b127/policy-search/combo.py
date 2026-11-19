"""best two-constant combinations; also fitting on assistant spans only (instead of spans + pooled)."""
import numpy as np, common as C, seqeval as E
import families as Fm  # prep + references (re-runs the family screen quietly into its own log lines)

L = []
def run(label, mk, grid, fit_sets=('span', 'pool')):
    fits, fa, res = E.eval_static(mk, grid, label, fit_sets=fit_sets)
    L.append(E.report(label, fits, fa, res))

qd = [x[0] for x in Fm.qgrid('dE', 'agree', 12)] + [1e9]
qe = [x[0] for x in Fm.qgrid('Ec', 'agree', 12)] + [1e9]
qn = [0, 1, 2, 3, 4, 6, 8, 1e9]
def mk1(x1, x2):
    return lambda t: (Fm.ii(t) | (Fm.live(t) & (t['ma'] >= 5) & Fm.cls_agree(t) & (t['dE'] > x1))) & ~(Fm.C_gate(t) & Fm.cls_split(t) & (t['pf'] >= x2))
run('COMBO ADD agree dE>x1 + VETO armed split pf>=x2', mk1, [(a, b) for a in qd for b in (0.0, 0.5, 0.9, 1.01)])
def mk2(x1, x2):
    return lambda t: Fm.ii(t) | (Fm.live(t) & (t['ma'] >= 5) & Fm.cls_agree(t) & (t['Ec'] > x1)) | (Fm.live(t) & (t['ma'] >= 5) & (t['nagree_past'] > x2))
run('COMBO ADD agree Ec>x1 | ADD nagree_past>x2', mk2, [(a, b) for a in qe for b in qn])
for fe, cl, side in (('dE', 'agree', '>'), ('Ec', 'agree', '>'), ('nagree_past', 'all', '>'), ('g3', 'agree', '>'), ('ma', 'agree', '>')):
    def mk(x, fe=fe, cl=cl):
        return lambda t: Fm.ii(t) | (Fm.live(t) & (t['ma'] >= 5) & Fm.CLS[cl](t) & (t[fe] > x))
    run(f'SPAN-FIT ADD {cl} {fe}>x', mk, Fm.qgrid(fe, cl) + [(1e9,)], fit_sets=('span',))
run('SPAN-FIT COMBO dE + veto armed split', mk1, [(a, b) for a in qd for b in (0.0, 0.5, 0.9, 1.01)], fit_sets=('span',))
open('/home/ubuntu/okc-work/serving/research/b127/policy-search/combo.txt', 'w').write('\n'.join(L) + '\n')
