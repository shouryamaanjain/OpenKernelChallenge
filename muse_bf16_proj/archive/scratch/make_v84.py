# v84 = v79 template + a quieter tuner: first pass 45 -> 101 reps, final top-3 135 -> 301 reps (each rep is one
# cold-L2 graph replay, ~0.05 ms: +~3 s of prepare for ~120 candidates; the judge's run-to-run tuner noise of
# +-0.3 us per candidate picked worse configs now and then)
# usage: python3 scratch/make_v84.py <out_tmpl> <cands_file>
import subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
subprocess.run(['python3', root + 'scratch/make_v79.py', out, cands], check=True, cwd=root)
s = open(root + out).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:90]
    s = s.replace(old, new)
rep('def _time(graphs, reps=45):', 'def _time(graphs, reps=101):')
rep('ts2 = _time([gs[i] for i in top], reps=135)', 'ts2 = _time([gs[i] for i in top], reps=301)')
for v_ in ('v79',):
    s = s.replace(f'Dense projections with losslessly compressed weights ({v_})', 'Dense projections with losslessly compressed weights (v84)')
open(root + out, 'w').write(s)
print("v84: tuner reps 101 / 301")
