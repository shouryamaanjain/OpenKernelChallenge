#!/usr/bin/env bash
# Interleaved timing of the route-row launch size (rig-only): the same calls in three builds, twice each, alternating,
# so that the drift between runs shows as the A-vs-A difference.
#   A = snap-V4 (8,192-row launches, token order)   B = wt-j at 8,192 rows   C = wt-j at 20,480 rows
cd /home/ubuntu/okc-work/serving/rig
for round in 1 2; do
  for cfg in "A snap-V4 8192" "B wt-j 8192" "C wt-j 20480"; do
    set -- $cfg
    docker exec okc-serve bash -c "cd /tmp && PYTHONPATH=/work/serving/$2/python python /work/serving/rig/bench/launch_size_bench.py --maxm $3 --out /work/serving/rig/logs/ab-$1$round.npy" 2>&1 | tail -2 | cut -c1-160 | sed "s/^/$1$round /"
  done
done
python3 - <<'PY'
import numpy as np
r = {k: np.load(f"logs/ab-{k}.npy") for k in ("A1", "B1", "C1", "A2", "B2", "C2")}
def cmp(x, y, name):
    for T in (16384, 8192):
        m = r[x][:, 0] == T
        rows, tx, ty = r[x][m, 3], r[x][m, 4], r[y][m, 4]
        line = f"{name} T={T}: mean x{ty.mean() / tx.mean():.3f}, slowest rank x{ty.reshape(-1, 8).max(1).mean() / tx.reshape(-1, 8).max(1).mean():.3f} |"
        for lo, hi in ((0, 8185), (8185, 16370), (16370, 20473), (20473, 99999)):
            k = (rows > lo) & (rows <= hi)
            if k.sum():
                line += f" rows<={hi if hi < 99999 else 'max'}: n={int(k.sum())} x{(ty[k] / tx[k]).mean():.3f}"
        print(line)
cmp("A1", "A2", "A vs A (drift)")
cmp("C1", "C2", "C vs C (drift)")
for i in "12":
    cmp("A" + i, "B" + i, f"round {i}: old build -> new build, same launch size")
    cmp("B" + i, "C" + i, f"round {i}: new build, 8,192 -> 20,480 rows")
    cmp("A" + i, "C" + i, f"round {i}: old build -> new build at 20,480")
PY
