"""Batch 36: joint fit of sched_sim_cal.py to both 32-user rungs (baseline N=4 and check 3 N=12). CPU only.

calibrate.py fitted the baseline first and then check 3 on the baseline's client parameters: check 3 then came out
with too short later-turn waits (TTFT p90 ~1.05 against 1.414, all turns ~1.25 against 1.806) and too slow decode
(~80 against 84.7). The parameters that set how requests bunch at the gate (output spread OUT_SD, client gap GAP,
tokenization + admission TOK, the overlap lag LAG) are shared by both runs and must be fitted to both at once.

For each shared tuple: the baseline's own costs (SM0 with the 1-user anchor, DEC1 with DEC0 = 12.26 - DEC1) on a
small grid, its best kept; then check 3's (replicated-cost scale, decode-cost scale, SP0) on a grid. Chunk costs come
from calibrate.py's bisection on TTFT first (the first wave does not depend on the later-turn parameters): C16
671.6 ms (baseline) and 536.9 ms (check 3), SP1 = (C16 - SP0) / 16384.
v2 (v1 log: calibrate_joint_v1.log): v1 put every kept member on a grid edge and left both walls ~5 s short
(173 vs 178 s, 140 vs 147 s), so v2 widens the cost grids and adds FIX, seconds added to both walls (one value,
the mean of the two shortfalls, >= 0): what the judge's wall holds that the model does not (staggered first
sends, the end tail, or the token count behind the wall conversion).
Joint loss = baseline loss + check-3 loss (weights as in calibrate.py), walls with FIX.
Argument `prior` (v3): restrict the check-3 decode scale to 0.85-0.95, the rig's measurement of patch-K/M's
decode kernels (about -3.4 ms per step at 32 users), instead of the free 0.8-1.1 (v2 picked 1.1: the decode step
cost and the interruption pattern trade off, so the free fit is not unique). Writes *_prior files. The kept ensemble (joint loss within 1.5x of
the best + 0.02) is written to calibration_joint.json. Run: python3 -I calibrate_joint.py
"""
import itertools
import json
import math
import multiprocessing as mp
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sched_sim_cal as sim  # noqa: E402

PRIOR = len(sys.argv) > 1 and sys.argv[1] == "prior"
DECS = (0.85, 0.9, 0.95) if PRIOR else (0.8, 0.9, 1.0, 1.1)
SUFFIX = "_prior" if PRIOR else ""

WALL = lambda tput: 32 * sim.TOKENS_PER_CONV / 8 / tput  # noqa: E731
T_BASE = dict(wall=WALL(23423.8), ttft_later=0.669, ttft_all=0.829, dec_p50=55.4, e2e_p50=49.8, e2e_lat=16.9)
T_C3 = dict(wall=WALL(28448.3), ttft_later=1.414, ttft_all=1.806, dec_p50=84.7, e2e_p50=60.1, e2e_lat=20.5)
W = dict(wall=4.0, ttft_later=1.5, ttft_all=1.0, dec_p50=1.5, e2e_p50=1.0, e2e_lat=0.5)
C16_BASE, C16_C3 = 671.6, 536.9


def loss(o, tgt):
    return sum(W[k] * math.log(o[k] / tgt[k]) ** 2 for k in tgt)


def base_p(out_sd, gap, tok, lag, sm0, dec1):
    return dict(sim.BASE, OUT_SD=out_sd, GAP=gap, TOK=tok, LAG=lag, SP0=70.0, SP1=(C16_BASE - 70.0) / 16384,
                SM0=sm0, SM1=(115.0 - sm0) / 753, DEC1=dec1, DEC0=12.26 - dec1, ACC=4.1, SLOTS=4)


def c3_p(pb, sms, decs, sp0):
    return dict(pb, SP0=sp0, SP1=(C16_C3 - sp0) / 16384, SM0=pb["SM0"] * sms, SM1=pb["SM1"] * sms,
                DEC0=pb["DEC0"] * decs, DEC1=pb["DEC1"] * decs, ACC=4.0, SLOTS=12)


def joint(ob, oc):
    fix = max(0.0, ((T_BASE["wall"] - ob["wall"]) + (T_C3["wall"] - oc["wall"])) / 2)
    lb = loss(dict(ob, wall=ob["wall"] + fix), T_BASE)
    lc = loss(dict(oc, wall=oc["wall"] + fix), T_C3)
    return lb + lc, lb, lc, fix


def fit_tuple(args):
    shared, seeds = args
    rows = []
    for sm0, dec1 in itertools.product((30.0, 60.0, 90.0), (0.5, 0.7)):
        pb = base_p(*shared, sm0, dec1)
        ob = sim.run(32, pb, seeds=seeds)
        for sms, decs, sp0 in itertools.product((0.6, 0.8, 1.0), DECS, (70.0, 120.0, 200.0)):
            pc = c3_p(pb, sms, decs, sp0)
            oc = sim.run(32, pc, seeds=seeds)
            lj, lb, lc, fix = joint(ob, oc)
            rows.append((lj, lb, lc, shared, dict(pb, FIX=fix), dict(pc, FIX=fix)))
    rows.sort(key=lambda r: r[0])
    return rows[:3]


def main():
    shared = list(itertools.product((20.0, 40.0, 80.0), (0.05, 0.25), (0.05, 0.15), (1, 2)))
    with mp.Pool(6) as pool:
        coarse = [r for rs in pool.map(fit_tuple, [(s, (0, 1, 2, 3)) for s in shared]) for r in rs]
    coarse.sort(key=lambda r: r[0])
    # refine the 12 best shared tuples with 8 seeds
    top = []
    for r in coarse:
        if r[3] not in top:
            top.append(r[3])
        if len(top) == 12:
            break
    with mp.Pool(6) as pool:
        fine = [r for rs in pool.map(fit_tuple, [(s, tuple(range(8))) for s in top]) for r in rs]
    fine.sort(key=lambda r: r[0])
    best = fine[0][0]
    keep = [r for r in fine if r[0] <= 1.5 * best + 0.02]
    print(f"joint fit v2: {len(shared)} shared tuples (out_sd, gap, tok, lag) x 6 baseline x 36 check-3 points; "
          f"refined 12; best joint loss {best:.4f}; kept {len(keep)}")
    for l, lb, lc, s, pb, pc in keep:
        print(f"  joint {l:.4f} (base {lb:.4f}, check3 {lc:.4f}) shared {s} base SM0 {pb['SM0']:.0f} DEC1 "
              f"{pb['DEC1']:.2f} | c3 SM0 {pc['SM0']:.1f} DEC0 {pc['DEC0']:.2f} DEC1 {pc['DEC1']:.3f} SP0 {pc['SP0']:.0f}"
              f" | FIX {pb['FIX']:.1f} s")
    l, lb, lc, s, pb, pc = keep[0]
    for name, p, tgt in (("baseline", pb, T_BASE), ("check 3", pc, T_C3)):
        o = sim.run(32, p, seeds=tuple(range(8)))
        o["wall"] += p["FIX"]
        print(f"best member, {name} (wall incl. FIX {p['FIX']:.1f} s): "
              + "  ".join(f"{k} {o[k]:.3f} ({tgt[k]:.3f})" for k in tgt))
        print(sim.describe(o))
    (HERE / f"calibration_joint{SUFFIX}.json").write_text(json.dumps(
        dict(c16_base=C16_BASE, c16_c3=C16_C3,
             members=[dict(joint=l, base_loss=lb, c3_loss=lc, shared=list(s), base=pb, check3=pc)
                      for l, lb, lc, s, pb, pc in keep]), indent=1))
    print(f"wrote calibration_joint{SUFFIX}.json")


if __name__ == "__main__":
    main()
