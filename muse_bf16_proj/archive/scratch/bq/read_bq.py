# Summarize a run's qkv tuner lines: BQ (code bit 24) vs non-BQ candidates per shape, plus the picks and per-shape judge us.
# usage: python3 scratch/bq/read_bq.py scratch/runs31/sub_v133bq_s.txt
import re, sys, ast
txt = open(sys.argv[1]).read()
for line in txt.splitlines():
    m = re.match(r"^\[tune\] (qkv_gate) m=(\d+): (.*)$", line)
    if not m: continue
    body = m.group(3)
    pick = re.search(r"-> (\(.*\))\s*$", body)
    rows = []
    for cm in re.finditer(r"(\('(?:rd|wq|mq|dg|lt)'[^|]*?\)) ([0-9.]+)", body):
        c = ast.literal_eval(cm.group(1)); t = float(cm.group(2))
        tag = ('BQ' if c[0] == 'rd' and (c[5] >> 24) & 1 else 'SWE' if c[0] == 'rd' and (c[5] >> 37) & 1 else c[0])
        rows.append((t, tag, c))
    rows.sort()
    best_bq = min((r for r in rows if r[1] == 'BQ'), default=None)
    best_other = min((r for r in rows if r[1] != 'BQ'), default=None)
    print(f"qkv m={m.group(2)}: best BQ {best_bq[0] if best_bq else '-'} {best_bq[2][5] if best_bq else ''} | best other {best_other[0]} {best_other[1]} {best_other[2]} | pick {pick.group(1) if pick else '?'}")
    print("   2nd round:", re.search(r"2nd: ([0-9. ]+)", body).group(1) if re.search(r"2nd: ([0-9. ]+)", body) else '-')
for line in txt.splitlines():
    if line.startswith(('SHAPE', 'LOAD')) or 'speedup' in line[:60] or line.startswith(('ok', 'done')):
        if 'qkv' in line or line.startswith('LOAD') or not line.startswith('SHAPE'):
            print(line)
