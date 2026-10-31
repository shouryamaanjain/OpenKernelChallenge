# tunecmp.py <run.json> [kind ...]: per-shape table from a run's [tune] lines: in-run pick, best candidate of each kind
# (default: mq, wq, rd, lt, dg, wqx, gx), and the delta of the best of each kind vs the pick (tuner us, same run)
import json, re, sys, ast
d = json.load(open(sys.argv[1]))
r = d.get('result') or d
kinds = sys.argv[2:] or ['mq', 'wq', 'rd', 'lt', 'dg', 'wqx', 'gx', 'ol', 'og', 'r8', 'rx']
log = r.get('log_tail') or ''
rows = []
for line in log.splitlines():
    mm = re.match(r"\[tune\] (\w+) m=(\d+): (.*)$", line)
    if not mm:
        continue
    layer, m, body = mm.group(1), int(mm.group(2)), mm.group(3)
    pick = body.split(' -> ')[-1].strip() if ' -> ' in body else ''
    main = body.split(' | 2nd:')[0].split(' -> ')[0]
    cands = []
    for part in main.split(' | '):
        part = part.strip()
        k = part.rfind(')')
        if k < 0:
            continue
        try:
            ch = ast.literal_eval(part[:k + 1]); t = float(part[k + 1:].strip())
        except Exception:
            continue
        cands.append((ch, t))
    if not cands:
        continue
    tp = next((t for ch, t in cands if str(ch) == pick), None)
    best = {}
    for ch, t in cands:
        kd = ch[0]
        if kd not in best or t < best[kd][1]:
            best[kd] = (ch, t)
    s = f"{layer:9s} m={m:<4d} pick {pick[:44]:44s} {tp if tp is not None else float('nan'):6.2f}"
    for kd in kinds:
        if kd in best:
            ch, t = best[kd]
            s += f" | {kd} {t:6.2f} ({t - tp:+.2f})" if tp is not None else f" | {kd} {t:6.2f}"
    rows.append((layer, m, s))
for layer, m, s in sorted(rows, key=lambda x: (x[0], x[1])):
    print(s)
