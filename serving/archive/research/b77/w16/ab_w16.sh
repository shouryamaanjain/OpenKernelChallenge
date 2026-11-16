#!/usr/bin/env bash
# Interleaved timing A = snap-X13, B = the w16 tree: route-row calls at 16,384 and 8,192 tokens (8 recorded windows x
# 8 ranks, best of 5 per call; rig/bench/launch_size_bench.py at 20,480-row launches), three rounds A B A B A B.
# The A-vs-A and B-vs-B lines give the drift between runs (it has been x0.996..x1.012); a real -2% shows as all three
# A -> B rounds at or below ~x0.985 with the drift lines inside +-1%. ~10 min.
#   B=<container path of the w16 tree> bash research/b77/w16/ab_w16.sh
set -u
A=/work/serving/snap-X13
B=${B:?set B to the container path of the w16 tree}
O=/work/serving/research/b77/w16/ab
docker exec okc-serve mkdir -p $O
for round in 1 2 3; do
  for cfg in "A $A" "B $B"; do
    set -- $cfg
    docker exec okc-serve bash -c "cd /tmp && PYTHONPATH=$2/python python /work/serving/rig/bench/launch_size_bench.py --maxm 20480 --out $O/$1$round.npy" 2>&1 | tail -2 | cut -c1-200
  done
done
python3 - <<'PY'
import numpy as np
O = "/home/ubuntu/okc-work/serving/research/b77/w16/ab/"
r = {k: np.load(O + k + ".npy") for k in ("A1", "B1", "A2", "B2", "A3", "B3")}
def cmp(x, y, name):
    for T in (16384, 8192):
        m = r[x][:, 0] == T
        tx, ty = r[x][m, 4], r[y][m, 4]
        rows = r[x][m, 3]
        print(f"{name} T={T}: mean rank x{ty.mean() / tx.mean():.4f} ({tx.mean():.1f} -> {ty.mean():.1f} us, "
              f"{1e3 * tx.sum() / rows.sum():.1f} -> {1e3 * ty.sum() / rows.sum():.1f} ns per row), "
              f"slowest rank x{ty.reshape(-1, 8).max(1).mean() / tx.reshape(-1, 8).max(1).mean():.4f}")
cmp("A1", "A2", "A vs A (drift 1-2)"); cmp("A2", "A3", "A vs A (drift 2-3)"); cmp("B1", "B3", "B vs B (drift 1-3)")
for i in "123":
    cmp("A" + i, "B" + i, f"round {i}: X13 -> w16")
# output checksums (abs-sum of each call's output): if A1 vs A2 agree (inputs seeded), A vs B must agree as well
for x, y in (("A1", "A2"), ("A1", "B1"), ("A2", "B2"), ("A3", "B3")):
    a, b = r[x][:, 5], r[y][:, 5]
    print(f"{x} vs {y}: output checksums identical in {int((a == b).sum())} of {len(a)} calls")
PY
