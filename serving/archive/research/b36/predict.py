"""Batch 36: predictions from the joint calibrated ensemble (calibration_joint.json). CPU only.

1. Out-of-sample check: the baseline ensemble (patch-E costs, default threshold 4) at 16 users (2 conversations per
   slot, as the scored run) against the scored run's 16-user rung, which the fit never saw.
2. Check 3's ensemble (patch-M costs) at 32 users: --min-free-slots-delay 4 / 8 / 12 / 16 / 20 / 24, and
   --layernorm-sp-min-tokens 1024 / 2048 / 4096 at delay 12 (the cost of an SP batch below 4,096 rows is the fitted
   SP0 + SP1 * rows + attention: SP0 is the least constrained parameter, so the ensemble spans 20-120 ms).
3. The same at 16 users (the delay can trigger there only above 16: allocatable = 32 - running >= 16).
Prints each configuration's ensemble median and range: tok/s/GPU, TTFT p90 later / all, decode p50, e2e p50,
and the time budget of the median member. Run: python3 -I predict.py [calibration file]
"""
import json
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sched_sim_cal as sim  # noqa: E402

SEEDS = tuple(range(8))
CAL = sys.argv[1] if len(sys.argv) > 1 else "calibration_joint.json"
cal = json.loads((HERE / CAL).read_text())
base = [m["base"] for m in cal["members"]]
c3 = [m["check3"] for m in cal["members"]]
KEYS = ("tput", "ttft_first", "ttft_later", "ttft_all", "dec_p50", "e2e_p50", "e2e_lat")


def run_fix(p, users):
    """A run with the calibration's wall offset FIX (s) added to the wall, tok/s/GPU rescaled to match."""
    o = sim.run(users, p, seeds=SEEDS)
    fix = p.get("FIX", 0.0)
    o["tput"] *= o["wall"] / (o["wall"] + fix)
    o["wall"] += fix
    return o


def ens(members, users, **over):
    outs = [run_fix(dict(p, **over), users) for p in members]
    med = {k: statistics.median(o[k] for o in outs) for k in KEYS}
    lo = {k: min(o[k] for o in outs) for k in KEYS}
    hi = {k: max(o[k] for o in outs) for k in KEYS}
    mid = sorted(outs, key=lambda o: o["tput"])[len(outs) // 2]
    return med, lo, hi, mid


def line(label, med, lo, hi, ref=None):
    gain = f" ({100 * (med['tput'] / ref - 1):+.1f}%, range {100 * (lo['tput'] / ref - 1):+.1f}..{100 * (hi['tput'] / ref - 1):+.1f})" if ref else ""
    return (f"{label:34s} tok/s/GPU {med['tput']:6.0f} [{lo['tput']:.0f}-{hi['tput']:.0f}]{gain}; TTFT later p90 "
            f"{med['ttft_later']:.2f} [{lo['ttft_later']:.2f}-{hi['ttft_later']:.2f}] s, all {med['ttft_all']:.2f}; "
            f"first {med['ttft_first']:.1f}; decode p50 {med['dec_p50']:.1f}; e2e p50 {med['e2e_p50']:.1f}")


print(f"{CAL}: ensembles of {len(base)} members (baseline and check 3 costs)\n")
print("== 1. out of sample: baseline costs at 16 users, default threshold (scored run: 21,352 tok/s/GPU, TTFT first "
      "46.8 s, later 0.299 s, decode p50 72.9, e2e p50 69.1)")
med, lo, hi, mid = ens(base, 16, SLOTS=4)
print(line("baseline @16, N=4", med, lo, hi))
print(sim.describe(mid))

print("\n== 2. patch-M costs at 32 users (check 3 = N 12: 28,448 tok/s/GPU, later 1.414 s, all 1.806 s, decode 84.7)")
med12, _, _, _ = ens(c3, 32, SLOTS=12)
ref = med12["tput"]
for n in (4, 8, 12, 16, 20, 24):
    med, lo, hi, mid = ens(c3, 32, SLOTS=n)
    print(line(f"N={n}", med, lo, hi, ref))
    if n in (4, 12, 16, 24):
        print(sim.describe(mid))
for spmin in (1024, 2048):
    med, lo, hi, mid = ens(c3, 32, SLOTS=12, SP_MIN=spmin)
    print(line(f"N=12, --layernorm-sp-min-tokens {spmin}", med, lo, hi, ref))
    print(sim.describe(mid))
for spmin in (1024,):
    for n in (8, 16):
        med, lo, hi, mid = ens(c3, 32, SLOTS=n, SP_MIN=spmin)
        print(line(f"N={n}, sp-min {spmin}", med, lo, hi, ref))

print("\n== 3. patch-M costs at 16 users (TTFT gate ~0.70 s: 2 x stock's 0.336-0.358 s)")
med4, _, _, _ = ens(c3, 16, SLOTS=4)
for n in (4, 12, 16, 20, 24):
    med, lo, hi, mid = ens(c3, 16, SLOTS=n)
    print(line(f"16 users, N={n}", med, lo, hi, med4["tput"]))
for spmin in (1024, 2048):
    med, lo, hi, mid = ens(c3, 16, SLOTS=12, SP_MIN=spmin)
    print(line(f"16 users, N=12, sp-min {spmin}", med, lo, hi, med4["tput"]))
    print(sim.describe(mid))
