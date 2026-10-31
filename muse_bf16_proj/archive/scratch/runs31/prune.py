# prune.py [--margin US] <run.json> ...: candidates that lost by more than MARGIN (tuner first-pass us, same run) in
# EVERY run where they were timed -> printed as a DROP dict for scratch/runs31/add_cands.py; plus win counts per shape
import ast, json, re, sys, collections
args = sys.argv[1:]
margin = 0.5
if args and args[0] == "--margin":
    margin = float(args[1]); args = args[2:]
lost = collections.defaultdict(lambda: collections.defaultdict(list))
wins = collections.defaultdict(collections.Counter)
for f in args:
    d = json.load(open(f)); r = d.get('result') or d
    seen = set()
    for line in (r.get('log_tail') or '').splitlines():
        m = re.match(r"\[tune\] (\w+) m=(\d+): (.*)$", line)
        if not m:
            continue
        key = (m.group(1), int(m.group(2)))
        if key in seen:
            continue
        seen.add(key)
        body = m.group(3)
        pick = body.split(' -> ')[-1].strip() if ' -> ' in body else None
        cands = []
        for part in body.split(' | 2nd:')[0].split(' -> ')[0].split(' | '):
            k = part.rfind(')')
            try:
                cands.append((ast.literal_eval(part[:k + 1].strip()), float(part[k + 1:].strip())))
            except Exception:
                pass
        if not cands:
            continue
        best = min(t for _, t in cands)
        for ch, t in cands:
            lost[key][ch].append(t - best > margin)
        if pick:
            wins[key][pick] += 1
drop = {}
for key, chs in sorted(lost.items()):
    dl = [ch for ch, v in chs.items() if all(v) and str(ch) not in wins[key]]
    if dl:
        drop[key] = dl
    print(f"{key[0]:9s} m={key[1]:<4d} picks {dict(wins[key])} | always lost by > {margin}: {len(dl)} of {len(chs)}")
print("DROP = " + repr(drop))
