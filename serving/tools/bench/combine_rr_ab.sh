#!/usr/bin/env bash
# Interleaved timing of the route-row combine redesign (rig-only): A = snap-V7, B = wt-t (V7 + research/b67/sass/
# combine_rr.diff), the same calls twice each, alternating; the A-vs-A line shows the drift between runs.
cd /home/ubuntu/okc-work/serving/rig
for round in 1 2; do
  for cfg in "A snap-V7" "B wt-t"; do
    set -- $cfg
    docker exec okc-serve bash -c "cd /tmp && PYTHONPATH=/work/serving/$2/python python /work/serving/rig/bench/launch_size_bench.py --maxm 20480 --out /work/serving/rig/logs/crr-$1$round.npy" 2>&1 | tail -2 | cut -c1-200
  done
done
python3 - <<'PY'
import numpy as np
r = {k: np.load(f"logs/crr-{k}.npy") for k in ("A1", "B1", "A2", "B2")}
def cmp(x, y, name):
    for T in (16384, 8192):
        m = r[x][:, 0] == T
        tx, ty = r[x][m, 4], r[y][m, 4]
        print(f"{name} T={T}: mean rank x{ty.mean() / tx.mean():.4f} ({tx.mean() * 1e3 if tx.mean() < 1 else tx.mean():.1f} -> {ty.mean() * 1e3 if ty.mean() < 1 else ty.mean():.1f}), slowest rank x{ty.reshape(-1, 8).max(1).mean() / tx.reshape(-1, 8).max(1).mean():.4f}")
cmp("A1", "A2", "A vs A (drift)")
cmp("B1", "B2", "B vs B (drift)")
for i in "12":
    cmp("A" + i, "B" + i, f"round {i}: V7 -> combine redesign")
PY
