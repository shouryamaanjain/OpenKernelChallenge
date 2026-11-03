# incumbents3 = incumbents2 with each bucket's incumbent replaced by tonight's consensus H200 pick: the most frequent pick
# across tonight's [tune] lines when it was picked in >= MINRUNS runs and in >= half of the runs that tuned the bucket,
# and it is in the base build's CANDS. Everything else keeps incumbents2's choice.
#   python3 scratch/runs33/mk_incumbents3.py <base.py> <out.py> <log.txt> [...]     (MINRUNS env, default 3)
import ast, collections, os, re, sys
BASE, OUT = sys.argv[1:3]
LOGS = sys.argv[3:]
MINRUNS = int(os.environ.get('MINRUNS', '3'))
s = open(BASE).read(); k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cands = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
g = {}; exec(open('scratch/runs33/incumbents2.py').read(), {}, g)
inc = dict(g['INCUMBENT'])
picks = collections.defaultdict(collections.Counter)
for f in LOGS:
    if not os.path.exists(f): continue
    for ln in open(f, errors='ignore'):
        m = re.match(r"\[tune\] (\w+) m=(\d+): .* -> (\(.*\))\s*$", ln)
        if m:
            try: picks[(m.group(1), int(m.group(2)))][ast.literal_eval(m.group(3))] += 1
            except Exception: pass
changed = []
for key, cnt in sorted(picks.items()):
    top, n = cnt.most_common(1)[0]
    runs = sum(cnt.values())
    old = inc.get(key)
    if top != old and n >= MINRUNS and 2 * n >= runs and top in cands.get(key, []):
        inc[key] = top; changed.append((key, old, top, n, runs))
    print(f"{key}: {runs} runs, top {top} x{n}" + (" -> NEW INCUMBENT" if changed and changed[-1][0] == key else ""))
assert all(v in cands[k] for k, v in inc.items() if k in cands), 'incumbent missing from the base CANDS'
open(OUT, 'w').write("INCUMBENT = " + repr(inc) + "\n")
print(f"{OUT}: {len(changed)} incumbents changed")
for key, old, top, n, runs in changed: print(f"   {key}: {old} -> {top} ({n}/{runs})")
