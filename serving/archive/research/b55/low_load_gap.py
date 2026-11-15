"""Batch 55 job 2 (CPU): the calibrated scheduler model (patch-M costs, no wall offset) at 1 / 4 / 16 / 32 users
against the Nov 15 scored run, to see how much wall the GPU-cost model does not explain at each load.
The model was fitted on the 32- and 16-user rungs only, so 1 and 4 users are out of sample."""
import json
import statistics
import types
import pathlib

B36 = pathlib.Path("/work/serving/research/b36")
src = (B36 / "sched_sim_cal.py").read_text()
sim = types.ModuleType("sim")
exec(compile(src, "sched_sim_cal", "exec"), sim.__dict__)
cal = json.loads((B36 / "calibration_joint_v2.json").read_text())
members = [m["check3"] for m in cal["members"]]
judge = {1: 11005.0, 4: 18610.2, 16: 24986.0, 32: 28654.6}
for users in (1, 4, 16, 32):
    cps = 1 if users == 32 else 2
    walls, tputs, budgets = [], [], []
    for p in members:
        o = sim.run(users, dict(p, SLOTS=12), seeds=(0, 1, 2, 3), convs_per_slot=cps)
        walls.append(o["wall"])
        tputs.append(o["tput"])
        budgets.append(o["budget"])
    wall_judge = users * cps * sim.TOKENS_PER_CONV / sim.GPUS / judge[users]
    w = statistics.median(walls)
    i = sorted(range(len(walls)), key=lambda k: walls[k])[len(walls) // 2]
    b = budgets[i]
    print(f"{users:2d} users ({cps} conv/slot): judge wall {wall_judge:6.1f} s ({judge[users]:.0f} tok/s/GPU); model wall "
          f"{w:6.1f} s [{min(walls):.1f}-{max(walls):.1f}] -> unexplained {wall_judge - w:+5.1f} s "
          f"({100 * (wall_judge - w) / wall_judge:+.1f}%); median member: first wave {b['first_wave']:.1f}, later SP "
          f"{b['later_sp']:.1f}, later replicated {b['later_small']:.1f}, decode {b['decode']:.1f}, idle {b['idle']:.1f} s",
          flush=True)
