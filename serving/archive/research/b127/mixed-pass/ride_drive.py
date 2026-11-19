"""b127 mixed-pass: the decoders ride prefill passes as 8-row verify tails, in the calibrated scheduler model.
CPU only. Base = research/b125/gate_d2.py's (calibration_joint_v2 check3 + layout D, gate 12).
Variants (cost added to the pass when the live decoders ride it; they then advance one DFlash step):
  A    replicated passes only (rows + 8B <= 2048 and < SP_MIN): 1.35 ms + 0.05 ms x B + 0.0438 ms x 8B
  Ahi  as A with 0.073 ms per row (the alternative fit) and the tails' attention charged at the prefill ATT rate
  A0   as A at zero cost (ceiling: the whole step rides free)
  B    every pass, SP / pipelined included (tail rows at that pass's per-row cost)
  B0   as B at zero cost
Prints per load: throughput ratio v base (mean of paired seeds, min..max), later / first TTFT p90, rides per run,
and the score change with the brief's elasticities (+10% at 1/4/16/32 users = +0.8/4.3/2.5/4.9% score)."""
import json
import statistics
import sys

sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b127/mixed-pass")
import sim_rider as m  # noqa: E402

base = json.load(open("/home/ubuntu/okc-work/serving/research/b36/calibration_joint_v2.json"))["members"][0]["check3"]
D = dict(CHUNK=49152, PIPE_MIN=16385, SP0P=10.0, SP1P=0.02748 * 0.95, SLOTS=12)
VAR = {
    "A": dict(RIDE=1),
    "Ahi": dict(RIDE=1, RIDE_ROW=0.073, RIDE_ATT=1.0),
    "A0": dict(RIDE=1, RIDE0=0.0, RIDE1=0.0, RIDE_ROW=0.0),
    "B": dict(RIDE=2),
    "B0": dict(RIDE=2, RIDE0=0.0, RIDE1=0.0, RIDE_ROW=0.0),
    # stock --enable-mixed-chunk tails (ONE token per decoder, no draft block), replicated passes only, plus a
    # host-sync bubble of 1 ms (overlap_utils.py resolve_mixed_spec_tails)
    "S1": dict(RIDE=1, RIDE_TOK1=1, RIDE0=1.3, RIDE1=0.0, RIDE_ROW=0.0438 / 8),
}
EL = {1: 0.08, 4: 0.43, 16: 0.25, 32: 0.49}
SEEDS = range(int(sys.argv[2]) if len(sys.argv) > 2 else 16)
names = sys.argv[1].split(",") if len(sys.argv) > 1 else list(VAR)


def sim(u, extra, s):
    p = dict(base)
    p.update(D)
    p.update(extra)
    return m.simulate(u, p, seed=s, convs_per_slot=1 if u == 32 else 2)


ref = {u: [sim(u, {}, s) for s in SEEDS] for u in EL}
for u in EL:
    r = ref[u]
    print(f"base {u:2d}u: tput {statistics.mean(x['tput'] for x in r):.0f} later p90 "
          f"{statistics.mean(x['ttft_later'] for x in r):.3f}s first p90 {statistics.mean(x['ttft_first'] for x in r):.1f}s "
          f"wall {statistics.mean(x['wall'] for x in r):.1f}s dec steps {statistics.mean(x['dec_steps'] for x in r):.0f}",
          flush=True)
for name in names:
    score = 0.0
    parts = []
    for u in EL:
        rs = [sim(u, VAR[name], s) for s in SEEDS]
        ratios = [a["tput"] / b["tput"] for a, b in zip(rs, ref[u])]
        g = statistics.mean(ratios) - 1
        score += EL[u] * g
        rides = statistics.mean(x["nb"].get("ride", 0) for x in rs)
        rbs = sum(x["nb"].get("ride_bs", 0) for x in rs) / max(sum(x["nb"].get("ride", 0) for x in rs), 1)
        parts.append(f"{u}u {100 * g:+.2f}% [{100 * (min(ratios) - 1):+.1f},{100 * (max(ratios) - 1):+.1f}] "
                     f"later p90 {statistics.mean(x['ttft_later'] for x in rs):.3f}s first p90 "
                     f"{statistics.mean(x['ttft_first'] for x in rs):.1f}s rides {rides:.0f} x{rbs:.1f}")
    print(f"{name:4s}: score {100 * score:+.2f}% | " + " | ".join(parts), flush=True)
