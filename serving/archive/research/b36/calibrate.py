"""Batch 36: fit sched_sim_cal.py to the judge's 32-user rungs, baseline first, then check 3. CPU only.

Baseline = Nov 14 scored run fe6bf0cd (patch-E, eager SP, default min-free-slots threshold 4), its 32-user rung.
Check 3 = job b85da425 (patch-M, the same flags + --min-free-slots-delay 12).
Targets: wall (tokens of the shape / 8 / tok_s_per_gpu), TTFT p90 later / all turns, decode p50, e2e p50, and e2e
mean (tok_s_per_user_e2e: its definition is not published; low weight, against the latency-sum candidate).

Structure of the fit:
1. The first wave is one uninterrupted chain of 145 SP chunks (no decode runs while a long prompt is mid-chunk and
   the gate is skipped), so its chunk cost C16 (ms of a 16,384-row chunk without attention) is solved by bisection
   on TTFT first p90 alone. SP1 = (C16 - SP0) / 16384.
2. Baseline: grid over the output-length spread OUT_SD, the client gap GAP, tokenization + admission TOK, the
   replicated prefill's fixed cost SM0 (SM1 from the 1-user anchor SM0 + 753 * SM1 = 115 ms: a later turn alone
   costs ~125 ms on the judge, ~10 ms of it attention at ~80K context) and DEC1 (DEC0 = 12.26 - DEC1: the 1 / 4-user
   fit of the rig model). SP0 = 70 (the rig fit; only a handful of baseline batches reach SP).
3. Check 3: OUT_SD, GAP, TOK and ATT stay; grid over SP0 (later-turn SP batches now carry it), a scale on the
   replicated costs and a scale on the decode costs (patch-M changed both); C16 again by bisection; ACC 4.0.
Every grid point within a loss band of the best is kept (the ensemble used for predictions).
Writes calibration.json and calibrate.log. Run: python3 -I calibrate.py
"""
import itertools
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sched_sim_cal as sim  # noqa: E402

SEEDS = tuple(range(8))
WALL = lambda tput: 32 * sim.TOKENS_PER_CONV / 8 / tput  # noqa: E731
T_BASE = dict(wall=WALL(23423.8), ttft_later=0.669, ttft_all=0.829, dec_p50=55.4, e2e_p50=49.8, e2e_lat=16.9)
T_C3 = dict(wall=WALL(28448.3), ttft_later=1.414, ttft_all=1.806, dec_p50=84.7, e2e_p50=60.1, e2e_lat=20.5)
FIRST = dict(base=101.592, c3=83.782)
W = dict(wall=4.0, ttft_later=1.5, ttft_all=1.0, dec_p50=1.5, e2e_p50=1.0, e2e_lat=0.5)
BAND = 1.5  # keep points with loss <= BAND x best + 0.01


def loss(o, tgt):
    return sum(W[k] * math.log(o[k] / tgt[k]) ** 2 for k in tgt)


def solve_c16(p, target, seeds=(0, 1)):
    lo, hi = 200.0, 1200.0
    for _ in range(22):
        mid = (lo + hi) / 2
        q = dict(p, SP1=(mid - p["SP0"]) / 16384)
        f = sim.run(32, q, seeds=seeds)["ttft_first"]
        lo, hi = (mid, hi) if f < target else (lo, mid)
    return (lo + hi) / 2


def grid(label, points, make, tgt):
    rows = []
    for x in points:
        p = make(*x)
        o = sim.run(32, p, seeds=SEEDS)
        rows.append((loss(o, tgt), x, p, o))
    rows.sort(key=lambda r: r[0])
    best = rows[0][0]
    keep = [r for r in rows if r[0] <= BAND * best + 0.01]
    print(f"== {label}: {len(rows)} points, best loss {best:.4f}, kept {len(keep)}")
    for l, x, p, o in keep[:8]:
        print(f"  loss {l:.4f} x {x}")
        print("    " + "  ".join(f"{k} {o[k]:.3f} ({tgt[k]:.3f})" for k in tgt))
    print(sim.describe(rows[0][3]))
    return keep


# 1. baseline chunk cost: the first wave does not depend on the later-turn parameters
p0 = dict(sim.BASE, SP0=70.0, ACC=4.1, SLOTS=4, OUT_SD=80.0)
c16_base = solve_c16(p0, FIRST["base"])
print(f"baseline C16 = {c16_base:.1f} ms per 16,384-row chunk (+ attention)")


def make_base(out_sd, gap, tok, sm0, dec1):
    return dict(sim.BASE, SP0=70.0, SP1=(c16_base - 70.0) / 16384, OUT_SD=out_sd, GAP=gap, TOK=tok, SM0=sm0,
                SM1=(115.0 - sm0) / 753, DEC1=dec1, DEC0=12.26 - dec1, ACC=4.1, SLOTS=4)


base_pts = list(itertools.product((0.0, 40.0, 80.0, 120.0), (0.05, 0.25, 0.5, 0.8), (0.05, 0.15, 0.3),
                                  (10.0, 25.0, 45.0), (0.7, 0.86, 1.0)))
keep_b = grid("baseline (patch-E, N=4)", base_pts, make_base, T_BASE)

# 2. check 3 on the best few baseline points
p1 = dict(keep_b[0][2], ACC=4.0, SLOTS=12)
c16_c3 = {}
keep_c = []
for lb, xb, pb, ob in keep_b[:4]:
    for sp0 in (20.0, 70.0, 120.0):
        key = (xb, sp0)
        c16 = solve_c16(dict(pb, SP0=sp0, ACC=4.0, SLOTS=12), FIRST["c3"])
        c16_c3[key] = c16

        def make_c3(sms, decs, pb=pb, sp0=sp0, c16=c16):
            return dict(pb, SP0=sp0, SP1=(c16 - sp0) / 16384, SM0=pb["SM0"] * sms, SM1=pb["SM1"] * sms,
                        DEC0=pb["DEC0"] * decs, DEC1=pb["DEC1"] * decs, ACC=4.0, SLOTS=12)

        pts = list(itertools.product((0.6, 0.7, 0.8, 0.9, 1.0), (0.75, 0.8, 0.85, 0.9, 0.95, 1.0)))
        for l, x, p, o in grid(f"check 3 on baseline {xb}, SP0 {sp0:g} (C16 {c16:.1f})", pts, make_c3, T_C3):
            keep_c.append((l, (xb, sp0, x), p, o))
keep_c.sort(key=lambda r: r[0])
best_c = keep_c[0][0]
keep_c = [r for r in keep_c if r[0] <= BAND * best_c + 0.01]
print(f"\n== check 3 ensemble: {len(keep_c)} points, best loss {best_c:.4f}")
for l, x, p, o in keep_c[:10]:
    print(f"  loss {l:.4f} x {x}")
print(sim.describe(keep_c[0][3]))
out = dict(c16_base=c16_base,
           base=[dict(loss=l, x=list(x), params=p) for l, x, p, o in keep_b],
           check3=[dict(loss=l, x=[list(x[0]), x[1], list(x[2])], params=p) for l, x, p, o in keep_c])
(HERE / "calibration.json").write_text(json.dumps(out, indent=1))
print("wrote calibration.json")
