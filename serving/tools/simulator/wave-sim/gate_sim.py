"""wave-sim (b127): min-free-slots-delay at 32 users under the Nov 19 calibration of layout_sim.py, many seeds,
paired (same seeds for every gate). 16 users: the gate never binds (running <= 16 leaves >= 16 of 32 slots).
    PYTHONDONTWRITEBYTECODE=1 python3 gate_sim.py [SEEDS]"""
import statistics
import sys

sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b127/wave-sim")
import layout_sim as L  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
for sp0p, pf, first_v in ((45.0, 24.8, 0.0), (45.0, 24.8, 0.3)):
    sp1p = L.fit(sp0p, pf, first_v, (0, 1, 2, 3, 4, 5))
    per = {}
    for slots in (8, 10, 12, 14, 16, 20):
        p = L.params(49152, 16384, sp1p, sp0p, pf, slots=slots, first_v=first_v)
        per[slots] = [L.run(32, p, (s,)) for s in range(n)]
    print(f"\nSP0P {sp0p}, PF {pf}, first-turn spread +-{first_v:.0%}, {n} paired seeds, 32 users:")
    for slots, rs in per.items():
        d = [r["tput"] / b["tput"] - 1 for r, b in zip(rs, per[12])]
        mu, se = statistics.mean(d), statistics.stdev(d) / n ** 0.5 if slots != 12 else 0.0
        s = L.score({32: 1 + mu})
        print(f"  gate {slots:2d}: 32u {mu:+.2%} +- {se:.2%} (paired SE); later TTFT p90 "
              f"{statistics.mean(r['ttft_later'] for r in rs):.2f} s, all-turn TTFT p90 {statistics.mean(r['ttft_all'] for r in rs):.2f} s;"
              f" score {s:.4f} ({s / L.JUDGE['frontier']['score'] - 1:+.2%})")
