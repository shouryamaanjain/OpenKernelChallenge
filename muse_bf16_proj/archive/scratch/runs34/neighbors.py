# Single-bit neighbors of each small-m rd incumbent that the H200 tuner has measured < NMIN times.
import json, re, glob, sys, collections, ast
NMIN = int(sys.argv[2]) if len(sys.argv) > 2 else 2
BITS = {25: 'TL2', 52: 'UN2', 53: 'LEAN', 57: 'PEEL', 38: 'VEE', 22: 'VEP', 59: 'UN4', 60: 'UNF', 61: 'ACC2', 62: 'EF', 44: 'TPL0', 45: 'TPL1'}
files = glob.glob('profiles/*.json') + glob.glob('scratch/runs*/*.json') + glob.glob('scratch/runs34/profiles/*.json') + glob.glob('scratch/*/*.json')
seen = set(); cnt = collections.Counter()
for f in sorted(set(files)):
    if f.endswith('.submit.json'): continue
    try: d = json.load(open(f))
    except Exception: continue
    if not isinstance(d, dict): continue
    r = d.get('result') or {}
    if not isinstance(r, dict): continue
    for line in (r.get('log_tail') or '').splitlines():
        mm = re.search(r"\[tune\] (\w+) m=(\d+): (.*)", line)
        if not mm: continue
        key = (f.split('/')[-1], line[:160])
        if key in seen: continue
        seen.add(key)
        body = mm.group(3).split(' | 2nd:')[0].split(' -> ')[0]
        for c, _ in re.findall(r"(\('[a-z0-9]+',.*?\)) ([0-9.]+)", body):
            cnt[(mm.group(1), int(mm.group(2)), c)] += 1
s = open(sys.argv[1]).read()
i0 = s.index("\nINCUMBENT = "); i1 = s.index("\n", i0 + 1)
inc = ast.literal_eval(s[i0 + len("\nINCUMBENT = "):i1])
out = {}
for (layer, m), ch in sorted(inc.items()):
    if ch[0] != 'rd' or m > 16: continue
    code = ch[5]
    nb = []
    for b, nm in BITS.items():
        c2 = code ^ (1 << b)
        cand = ch[:5] + (c2,)
        n = cnt[(layer, m, repr(cand))]
        on = 'on' if (c2 >> b) & 1 else 'off'
        if n < NMIN: nb.append((nm + '_' + on, cand, n))
    out[(layer, m)] = nb
    print(f"{layer} m={m} inc n={cnt[(layer, m, repr(ch))]}: untried " + ", ".join(f"{a}(n={n})" for a, _, n in nb))
