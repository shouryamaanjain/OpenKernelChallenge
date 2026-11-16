"""Is decode's busiest rank a STATIC property (same rank every step) or dynamic? Explains why host assignment by average
rank load cannot beat round-robin. Same decode steps as table_study.py (seed 68, 8000 steps, 60 layers)."""
import sys

import numpy as np

sys.path.insert(0, "/work/serving/research/b68/table")
from table_study import A, BS, NL, Steps  # noqa: E402


def main():
    dec = np.asarray(np.load(A + "routes_night1.npy", mmap_mode="r")[:, 1:61]).astype(np.int64)
    rng = np.random.default_rng(68)
    test = {B: Steps(dec, 0, dec.shape[0], B, 8000, rng) for B in BS}
    print("B    E[max D]  max E[D_r]  mean E[D_r]  P(busiest = on-average-busiest rank)  between-rank var / total var")
    for B in BS:
        d = test[B].d0.astype(float)  # [NL, S, 8]
        emax = d.max(2).mean()
        mean_r = d.mean(1)  # [NL, 8]
        maxe = mean_r.max(1).mean()
        top = mean_r.argmax(1)
        p = np.mean([(d[li].argmax(1) == top[li]).mean() for li in range(NL)])
        between = mean_r.var(1).mean()
        total = d.reshape(NL, -1).var(1).mean()
        print(f"{B:<4d} {emax:8.2f}  {maxe:10.2f}  {mean_r.mean():11.2f}  {p:36.2f}  {between / total:28.2f}")


if __name__ == "__main__":
    main()
