"""Batch 55 job 3 (CPU): --min-free-slots-delay N at 32 users with the per-row costs of R / S2 / U / V2.

Uses Batch 36's calibrated scheduler model (research/b36/sched_sim_cal.py, joint ensemble calibration_joint_v2.json,
check-3 members = patch-M costs, each with its wall offset FIX) and rescales the cost of a sequence-parallel batch of
R rows by the mechanisms each tree adds, as functions of R (estimates, labelled in the report):
  expert share of an SP batch's per-row cost  XS = 0.57 (patch-M on the judge: experts ~58% of an SP chunk)
  collective share                            CS = 0.20
  lending (S2: R >= 8,192; V2: R >= 5,120): expert part x LEND(R): 0.80 at >= 6,144 rows, 0.87 at 5,120-6,143
       (H100 bench of V2: x0.796 at 16K, x0.809 at 8K, x0.803 at 6K, x0.87 at 5,120); variant 'half' = half of it
  pipelined collectives (R and later; parts 2 from 8,192 padded rows, 4 from 16,384): collective part
       hidden by 12.5% / 20% (R's predicted -2.5% / -4% of a chunk)
  replicated o_proj (U; every SP pass): x0.965 of the per-row cost (-0.3..-0.4 ms of ~10.3 ms per layer at 16K)
  R's F1 at decode: DEC0 x0.97 (~0.35 ms of a 10.9 ms step at 1 user)
Prints, per stack and N in 8 / 12 / 16 / 20: the ensemble median tok/s/GPU (range), TTFT p90 first / later / all,
decode p50, and the median member's time budget (later-turn batches: count, rows, requests).
Run: python3 -I delay_sim.py [members] [seeds]
"""
import json
import pathlib
import statistics
import sys
import types

B36 = pathlib.Path("/work/serving/research/b36")
src = (B36 / "sched_sim_cal.py").read_text()
old = 'ms = p["SP0"] + p["SP1"] * rows + p["ATT"] * att / 1000'
assert src.count(old) == 1
src = src.replace(old, 'ms = p["SP0"] + p["SP1"] * rows * p["SPF"](rows) + p["ATT"] * att / 1000')
sim = types.ModuleType("sim")
exec(compile(src, "sched_sim_cal", "exec"), sim.__dict__)

XS, CS = 0.57, 0.20


def factor(lend_min, lend_full, pipe, oproj):
    def f(rows):
        x = 1.0
        if lend_min and rows >= lend_min:
            lend = 0.80 if rows >= 6144 else 0.87
            if lend_full is False:
                lend = 1 - (1 - lend) / 2
            x -= XS * (1 - lend)
        if pipe:
            if rows >= 16384:
                x -= CS * 0.20
            elif rows >= 8192:
                x -= CS * 0.125
        if oproj:
            x *= 0.965
        return x
    return f


STACKS = {
    "M (scored)": dict(SPF=factor(0, True, False, False), DECF=1.0),
    "R": dict(SPF=factor(0, True, True, False), DECF=0.97),
    "S2 (R + lending >= 8,192)": dict(SPF=factor(8192, True, True, False), DECF=0.97),
    "U (S2 + replicated o_proj)": dict(SPF=factor(8192, True, True, True), DECF=0.97),
    "W (U + V2: lending >= 5,120)": dict(SPF=factor(5120, True, True, True), DECF=0.97),
    "W, lending at half the bench": dict(SPF=factor(5120, False, True, True), DECF=0.97),
}


def main():
    nmem = int(sys.argv[1]) if len(sys.argv) > 1 else 34
    seeds = tuple(range(int(sys.argv[2]) if len(sys.argv) > 2 else 4))
    cal = json.loads((B36 / "calibration_joint_v2.json").read_text())
    members = [m["check3"] for m in cal["members"]][:nmem]

    def run(p):
        o = sim.run(32, p, seeds=seeds)
        fix = p.get("FIX", 0.0)
        o["tput"] *= o["wall"] / (o["wall"] + fix)
        o["wall"] += fix
        return o

    m = STACKS["M (scored)"]
    ref = statistics.median(run(dict(p, SLOTS=12, SPF=m["SPF"], DEC0=p["DEC0"] * m["DECF"]))["tput"] for p in members)
    print(f"reference: M at N=12, ensemble median {ref:.0f} tok/s/GPU ({len(members)} members x {len(seeds)} seeds; "
          "judge: 28,448 check / 28,655 scored)")
    for name, st in STACKS.items():
        print(f"== {name}")
        for n in (8, 12, 16, 20):
            outs = [run(dict(p, SLOTS=n, SPF=st["SPF"], DEC0=p["DEC0"] * st["DECF"])) for p in members]
            t = [o["tput"] for o in outs]
            med = statistics.median(t)
            mid = sorted(outs, key=lambda o: o["tput"])[len(outs) // 2]
            print(f"  N={n:2d}: tok/s/GPU {med:6.0f} [{min(t):.0f}-{max(t):.0f}] ({100 * (med / ref - 1):+.1f}% vs M N=12); "
                  f"TTFT p90 first {statistics.median(o['ttft_first'] for o in outs):.1f} s, later "
                  f"{statistics.median(o['ttft_later'] for o in outs):.2f} s, all {statistics.median(o['ttft_all'] for o in outs):.2f} s; "
                  f"decode p50 {statistics.median(o['dec_p50'] for o in outs):.1f}", flush=True)
            b, nb, rb, qb = mid["budget"], mid["nb"], mid["rows_b"], mid["reqs_b"]
            print(f"        median member: first wave {b['first_wave']:.1f} s; later SP {b['later_sp']:.1f} s in "
                  f"{nb['later_sp']:.1f} batches of {rb['later_sp'] / max(nb['later_sp'], 1):.0f} rows "
                  f"({qb['later_sp'] / max(nb['later_sp'], 1):.1f} req), replicated {b['later_small']:.1f} s in "
                  f"{nb['later_small']:.1f} batches of {rb['later_small'] / max(nb['later_small'], 1):.0f} rows; decode "
                  f"{b['decode']:.1f} s in {mid['dec_steps']:.0f} steps (mean batch {mid['dec_mean_bs']:.1f})", flush=True)


if __name__ == "__main__":
    main()
