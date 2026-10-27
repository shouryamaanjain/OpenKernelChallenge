# per-shape H200 times of scored runs from the profiles/*.txt tables: python3 scratch/cmpruns.py a.txt b.txt ...
import re, sys
runs = []
for f in sys.argv[1:]:
    t, sp = {}, None
    for line in open(f):
        mm = re.match(r'layer=(\S+) load=(.+?) m=(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)x', line)
        if mm: t[(mm.group(2), mm.group(1), int(mm.group(3)))] = (float(mm.group(5)), float(mm.group(4)))
        if line.startswith('speedup '): sp = float(line.split()[1])
    runs.append((f.split('/')[-1].split('.')[0], t, sp))
keys = list(runs[0][1])
print(f"{'load':10s} {'layer':9s} {'m':>4s} {'sgl':>7s} " + " ".join(f"{n[-8:]:>8s}" for n, _, _ in runs))
for k in keys:
    print(f"{k[0]:10s} {k[1]:9s} {k[2]:4d} {runs[0][1][k][1]:7.2f} " + " ".join(f"{t.get(k, (0, 0))[0]:8.2f}" for _, t, _ in runs))
print("speedup", " ".join(f"{s:.4f}" for _, _, s in runs))
