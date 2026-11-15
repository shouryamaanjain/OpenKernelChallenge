"""Batch 37: time budget per load from the Batch 36 calibrated scheduler model, checked against the Nov 15 scored run
(job 724b81b5, patch-M + eager-SP flags + --min-free-slots-delay 12). CPU only.

The two Batch 36 ensembles (calibration_joint.json: free decode cost; calibration_joint_prior.json: decode cost held to
the rig's patch-K/M measurement) were fitted at 32 users only. Here their patch-M members run at 1, 4 and 16 users
(2 conversations per slot, as the judge) and at 32, and their outputs are compared with the scored run's rungs: an
out-of-sample test at 1 / 4 / 16 users.

The 32-user fit needed a wall offset FIX (6-7 s) the model does not explain. Two readings are reported:
  per-forward: FIX / (forwards of the 32-user run) per forward, at every load (scheduler or host time per forward);
  none: no offset (if FIX was a start or tail of the 32-user run only).
Per load: tok/s/GPU against the judge, TTFT p90 first / later, decode p50, e2e p50 / mean, and the budget per
conversation (s): first-turn prefill (any forward holding first-turn rows), later-turn prefill (replicated and SP),
decode, idle (nothing to run: client gap, tokenization), and the offset. Run: python3 -I budget_loads.py
"""
import json
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
B36 = HERE.parent / "b36"
sys.path.insert(0, str(B36))
import sched_sim_cal as sim  # noqa: E402

SEEDS = tuple(range(6))
JUDGE = json.loads((HERE.parent / "b33" / "judge-724b81b5.json").read_text())["result"]
RUNG = {g["concurrency"]: g for g in JUDGE["rungs"]}


def forwards(o):
    return o["dec_steps"] + o["nb"]["first_chunks"] + o["nb"]["later_sp"] + o["nb"]["later_small"]


def run(p, users, reading, fix_per_fwd):
    o = sim.run(users, p, seeds=SEEDS)
    off = fix_per_fwd * forwards(o) if reading == "per-forward" else 0.0
    o["tput"] *= o["wall"] / (o["wall"] + off)
    o["off"] = off
    o["wall"] += off
    return o


def main():
    for cal in ("calibration_joint.json", "calibration_joint_prior.json"):
        members = [m["check3"] for m in json.loads((B36 / cal).read_text())["members"]]
        # the 32-user forward count of each member sets its per-forward offset
        per_fwd = []
        for p in members:
            o32 = sim.run(32, dict(p, SLOTS=12), seeds=SEEDS)
            per_fwd.append(p.get("FIX", 0.0) / forwards(o32))
        print(f"== {cal}: {len(members)} members; per-forward offset {1000 * statistics.median(per_fwd):.2f} ms "
              f"(median)")
        for reading in ("per-forward", "none"):
            print(f"-- offset reading: {reading}")
            for users in (1, 4, 16, 32):
                outs = [run(dict(p, SLOTS=12), users, reading, f) for p, f in zip(members, per_fwd)]
                med = lambda k: statistics.median(o[k] for o in outs)  # noqa: E731
                lo = lambda k: min(o[k] for o in outs)  # noqa: E731
                hi = lambda k: max(o[k] for o in outs)  # noqa: E731
                g = RUNG[users]
                convs = users * (1 if users == 32 else 2)
                b = {k: statistics.median(o["budget"][k] for o in outs) / convs for k in outs[0]["budget"]}
                b["later"] = statistics.median((o["budget"]["later_sp"] + o["budget"]["later_small"]) / convs
                                               for o in outs)
                off = statistics.median(o["off"] for o in outs) / convs
                wall = med("wall") / convs
                print(f"  {users:2d} users: tok/s/GPU {med('tput'):6.0f} [{lo('tput'):.0f}-{hi('tput'):.0f}] (judge "
                      f"{g['tok_s_per_gpu']:.0f}, {100 * (med('tput') / g['tok_s_per_gpu'] - 1):+.1f}%); TTFT first "
                      f"{med('ttft_first'):.2f} ({g['ttft_first_p90_s']:.2f}), later {med('ttft_later'):.3f} "
                      f"({g['ttft_later_p90_s']:.3f}); decode p50 {med('dec_p50'):.1f} ({g['tok_s_per_user_p50']}); "
                      f"e2e p50 {med('e2e_p50'):.1f} ({g['tok_s_per_user_e2e_p50']}), mean {med('e2e_lat'):.1f} "
                      f"({g['tok_s_per_user_e2e']})")
                parts = [("first-turn prefill", b["first_wave"]), ("later-turn prefill", b["later"]),
                         ("decode", b["decode"]), ("idle", b["idle"]), ("offset", off)]
                print("      per conversation (GPU-serial, s): " + ", ".join(
                    f"{n} {v:.2f} ({100 * v / wall:.0f}%)" for n, v in parts) + f"; wall {wall:.2f}")
                mid = sorted(outs, key=lambda o: o["tput"])[len(outs) // 2]
                print("      " + sim.describe(mid).replace("\n", "\n      "))


if __name__ == "__main__":
    main()
