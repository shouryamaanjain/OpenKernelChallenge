"""Cost of one lone 74,160-token first turn's passes under sched_sim_even.py's pass_cost (CPU only, no scheduler):
neither / halves / even split, per layout, per H, with the claim's pure line (PF = 0) and with PF = 0.4 / EXPO.
    python3 research/b95/lone_prompt_cost.py
"""
import sys

sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b95")
import sched_sim_even as m  # noqa: E402
from even_sweep import BASE, COST, LAYOUTS  # noqa: E402

FIRST = 74160


def passes(chunk, even):
    left, done, out = FIRST, 0, []
    while left:
        take = min(left, chunk)
        if even and chunk < left < 2 * chunk:
            take = m.ceil_align(-(-left // 2), 8)
        out.append((done, take))
        done += take
        left -= take
    return out


def cost(p, plan):
    tot, desc = 0.0, []
    for c0, take in plan:
        att = take * c0 + take * (take - 1) / 2
        ms, parts = m.pass_cost(take, p["ATT"] * att / 1000, p)
        tot += ms
        desc.append(f"{take}{'=' + '+'.join(map(str, parts)) if parts and len(parts) > 1 else ''}:{ms:.0f}")
    return tot, " ".join(desc)


print("unpipelined vs pipelined per layer (ms, no attention): one part (SP0 + SP1 r) / 62 = "
      f"{BASE['SP0'] / 62:.3f} + {BASE['SP1'] / 62:.6f} r; two parts (SP0P + SP1P r) / 62 = {10 / 62:.3f} + {0.0212 / 62:.6f} r")
for r in (8624, 6241, 13824):
    print(f"  {r} rows: one part {(BASE['SP0'] + BASE['SP1'] * r) / 62:.2f} ms/layer, two parts {(10 + 0.0212 * r) / 62:.2f}"
          f" (+ PF {0.4 * (2 - r / 16384):.2f}); attention adds the same to both")
for label, extra in (("pure line (PF 0, the claim)", dict(PF=0.0)), ("PF 0.4", {}), ("PF 0.4 + EXPO", dict(EXPO=1))):
    print(f"== {label}")
    for ln, lay in LAYOUTS.items():
        for h in (0.0, 1.0, 1.5, 2.5, 3.5):
            p = dict(BASE); p.update(COST); p.update(lay); p.update(extra); p["H"] = h
            n, nd = cost(p, passes(lay["CHUNK"], False))
            hv, hd = cost(dict(p, HALVES=1), passes(lay["CHUNK"], False))
            ev, ed = cost(p, passes(lay["CHUNK"], True))
            print(f"  {ln:5s} H {h:3.1f}: neither {n:6.0f} ms | halves {hv - n:+5.0f} | even {ev - n:+5.0f}   "
                  + (f"[{nd} | {hd} | {ed}]" if h in (0.0, 3.5) else ""))
