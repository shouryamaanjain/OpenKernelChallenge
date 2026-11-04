# Per shape: each run's tuner pick, its in-prepare (tuner) time, and the judge time - spots twins that win in prepare
# but lose on the judge.   python3 scratch/runs34/picks_table.py <run.txt ...> [-- shape ...]   (shape like "o m=256")
import re, sys
args = sys.argv[1:]
shapes = None
if '--' in args:
    i = args.index('--'); shapes = [' '.join(args[i + 1:][k:k + 2]) for k in range(0, len(args) - i - 1, 2)]; args = args[:i]
for f in args:
    t = open(f, errors='ignore').read()
    name = f.split('/')[-1].replace('.txt', '')
    head = t.splitlines()[0] if t else ''
    sc = re.search(r' True ([0-9.]+)', head)
    judge = {}
    for m in re.finditer(r"SHAPE \S+ \S+\s+(\S+)\s+m=(\d+)\s+ours\s+([0-9.]+)", t):
        judge[f"{m.group(1)} m={m.group(2)}"] = float(m.group(3))
    for m in re.finditer(r"\[tune\] (\w+ m=\d+): (.*) -> (\(.*\))", t):
        k, body, pick = m.group(1), m.group(2), m.group(3)
        if shapes and k not in shapes: continue
        tp = re.search(re.escape(pick) + r" ([0-9.]+)", body)
        print(f"{name:16s} {sc.group(1)[:6] if sc else '?':6s} {k:16s} pick {pick[:44]:44s} tuner {tp.group(1) if tp else '?':>5s} judge {judge.get(k, float('nan')):6.2f}")
