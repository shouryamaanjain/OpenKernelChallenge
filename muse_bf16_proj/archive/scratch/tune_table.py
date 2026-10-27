# Per-shape table of tuner candidates from one or more run / check logs ([tune] lines; the 2nd-pass times map to the
# first pass's top 3 in order). Times are in-run only: compare candidates within a log, never across logs.
# usage: python3 scratch/tune_table.py log1 [log2 ...] [--shape qkv_gate:1]
import ast, re, sys
want = None
argv = sys.argv[1:]
if '--shape' in argv:
    i = argv.index('--shape'); want = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
args = argv
pat = re.compile(r"\[tune\] (\w+) m=(\d+): (.*?)(?: \| 2nd: ([\d. ]+))? -> (\(.*\))\s*$")
for fn in args:
    print(f"== {fn}")
    seen = set()
    for line in open(fn, errors='replace'):
        mt = pat.search(line)
        if not mt:
            continue
        layer, m, body, sec, pick = mt.group(1), int(mt.group(2)), mt.group(3), mt.group(4), mt.group(5)
        if (layer, m) in seen:
            continue
        seen.add((layer, m))
        if want and want != f"{layer}:{m}":
            continue
        items = []
        for part in body.split(' | '):
            j = part.rfind(')')
            try:
                items.append((ast.literal_eval(part[:j + 1].strip()), float(part[j + 1:])))
            except Exception:
                pass
        best2 = {}
        if sec:
            top = sorted(range(len(items)), key=lambda i: items[i][1])[:3]
            for j, v in enumerate(sec.split()):
                if j < len(top):
                    best2[top[j]] = float(v)
        rows = sorted(range(len(items)), key=lambda i: (best2.get(i, items[i][1] - 0.0)))
        ref = min(best2.values()) if best2 else min(t for _, t in items)
        print(f"  {layer} m={m}: pick {pick}")
        for i in rows[:8]:
            c, t = items[i]
            t2 = best2.get(i)
            print(f"     {t:6.1f} {'' if t2 is None else f'2nd {t2:6.2f}':>10}  {c}")
