"""Even split vs halves under sched_sim_even.py (CPU only).

    python3 research/b95/even_sweep.py [--seeds 48] [--hs 0.5,1.0,1.5,2.5,3.5] [--even 2] [--pf 0.4] [--expo]
                                       [--spread 0] [--layouts today,A3,D] [--variants halves,even,both] [--diag]
Throughput change of each variant against "neither" (same layout, same H, same requests: CRN, paired seeds) at
1 / 4 / 16 / 32 users, and the score change from rig/analysis/score_predict.py's model on the Nov 17 scored run
(logs/judge-e9e77289.json, both coordinates of a load point scaled by the throughput ratio).
"""
import argparse
import json
import math
import multiprocessing as mp
import sys

sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b95")
sys.path.insert(0, "/home/ubuntu/okc-work/serving/rig/analysis")
import sched_sim_even as m  # noqa: E402
import score_predict as sp  # noqa: E402

BASE = json.load(open("/home/ubuntu/okc-work/serving/research/b36/calibration_joint_v2.json"))["members"][0]["check3"]
# Cost lines: SP0P / SP1P = log Nov 16 23:30 (two parts); SP1P3 = two parts' 0.0212 less 62 x (6.72 - 6.36) / 16,384
# (timeline sim, three parts with the power-cap stretch, log Nov 17 14:20); PF = 0.4 ms GPU per part-layer (log Nov 17
# 09:55: +0.2 ms per 16,384 rows for 1.5x the parts); X0 / XR = exchange time per part-layer (EXPO only): 5.4 pulled
# exchanges x ~0.28 ms + the bytes, XR = (SP1 - SP1P) / 62.
COST = dict(SP0P=10.0, SP1P=0.0212, SP1P3=0.0212 - 62 * (6.72 - 6.36) / 16384, PF=0.4, L=62, LF=16, X0=1.5,
            XR=(0.025445556640625 - 0.0212) / 62, CRN=1)
LAYOUTS = {"today": dict(CHUNK=32768, PART=16384), "A3": dict(CHUNK=32768, PART=10928),
           "D": dict(CHUNK=49152, PART=16384)}
LOADS = (1, 4, 16, 32)

_score = None


def score_change(ratios):
    """Score factor - 1 from per-load throughput ratios, with score_predict.py's frontier model."""
    global _score
    if _score is None:
        res = json.load(open("/home/ubuntu/okc-work/serving/rig/logs/judge-e9e77289.json"))
        res = res.get("result") or res
        ours = {g["concurrency"]: (g["tok_s_per_user_e2e"], g["tok_s_per_gpu"]) for g in res["rungs"]}
        stock = {pt["concurrency"]: (pt["tok_s_per_user"], pt["stock_tok_s_per_gpu"]) for pt in res["frontier"]["points"]}
        _score = (ours, stock)
    ours, stock = _score

    def sc(o):
        new = {c: sp.read_curve(list(o.values()), stock[c][0]) for c in stock}
        return math.exp(sum(math.log(new[c] / stock[c][1]) for c in stock) / len(stock))

    scaled = {c: (ours[c][0] * ratios.get(c, 1.0), ours[c][1] * ratios.get(c, 1.0)) for c in ours}
    return sc(scaled) / sc(ours) - 1


def elastic(ratios):
    e = {1: math.log(1.010) / math.log(1.1), 4: math.log(1.045) / math.log(1.1), 16: math.log(1.023) / math.log(1.1),
         32: math.log(1.049) / math.log(1.1)}
    return math.exp(sum(e[c] * math.log(r) for c, r in ratios.items())) - 1


def job(args):
    lname, h, vname, rule, u, seeds, extra = args
    p = dict(BASE); p.update(COST); p.update(LAYOUTS[lname]); p.update(extra); p["H"] = h; p.update(rule)
    o = m.run(u, p, seeds=seeds)
    return (lname, h, vname, u), dict(tput=o["per_seed_tput"], wall=o["wall"], stats=o["stats"], budget=o["budget"],
                                      ttft_first=o["ttft_first"], ttft_later=o["ttft_later"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=48)
    ap.add_argument("--hs", default="0.5,1.0,1.5,2.5,3.5")
    ap.add_argument("--even", type=int, default=2)
    ap.add_argument("--smart", action="store_true")
    ap.add_argument("--pf", type=float, default=0.4)
    ap.add_argument("--expo", action="store_true")
    ap.add_argument("--spread", type=float, default=0.0)
    ap.add_argument("--halves-min", type=int, default=4096)
    ap.add_argument("--layouts", default="today,A3,D")
    ap.add_argument("--variants", default="halves,even,both")
    ap.add_argument("--diag", action="store_true", help="print pass statistics of 'neither' per load")
    ap.add_argument("--set", default="", help="extra model keys, e.g. OUT_SD=60,GAP=0.25")
    ap.add_argument("--json")
    a = ap.parse_args()
    seeds = tuple(range(a.seeds))
    extra = dict(PF=a.pf, EXPO=1 if a.expo else 0, FIRST_SPREAD=a.spread, HALVES_MIN=a.halves_min)
    for kv in filter(None, a.set.split(",")):
        k, v = kv.split("=")
        extra[k] = float(v)
    ev = dict(EVEN=a.even, EVEN_SMART=1 if a.smart else 0)
    rules = {"neither": {}, "halves": dict(HALVES=1), "even": dict(ev), "both": dict(ev, HALVES=1)}
    hs = [float(x) for x in a.hs.split(",")]
    layouts = a.layouts.split(",")
    variants = a.variants.split(",")
    jobs = [(ln, h, v, rules[v], u, seeds, extra) for ln in layouts for h in hs for v in ["neither"] + variants for u in LOADS]
    with mp.Pool(min(14, mp.cpu_count())) as pool:
        res = dict(pool.map(job, jobs))
    print(f"# seeds {a.seeds} (CRN), EVEN={a.even}{' SMART' if a.smart else ''}, PF={a.pf}, EXPO={int(a.expo)}, "
          f"FIRST_SPREAD={a.spread}, HALVES_MIN={a.halves_min} {a.set}")
    out = {}
    for ln in layouts:
        print(f"## layout {ln}: throughput change vs neither at 1 / 4 / 16 / 32 users (%), score change (%) "
              f"score_predict [elasticities]; +-: 2 s.e. of the paired 4-user change")
        for h in hs:
            cells = []
            for v in variants:
                ratios, se4 = {}, 0.0
                for u in LOADS:
                    b, x = res[(ln, h, "neither", u)]["tput"], res[(ln, h, v, u)]["tput"]
                    ratios[u] = sum(x) / sum(b)
                    if u == 4:
                        d = [math.log(xi / bi) for xi, bi in zip(x, b)]
                        mu = sum(d) / len(d)
                        se4 = 2 * math.sqrt(sum((di - mu) ** 2 for di in d) / (len(d) - 1) / len(d))
                s1, s2 = score_change(ratios), elastic(ratios)
                out[f"{ln}|{h}|{v}"] = dict(ratios=ratios, score=s1, score_el=s2, se4=se4)
                cells.append(f"{v}: " + "/".join(f"{100 * (ratios[u] - 1):+.2f}" for u in LOADS)
                             + f" -> {100 * s1:+.2f} [{100 * s2:+.2f}] (+-{100 * se4:.2f})")
            print(f"H {h:3.1f} | " + " | ".join(cells))
        if a.diag:
            for h in hs[:1] + hs[-1:]:
                for v in ["neither"] + variants:
                    for u in LOADS:
                        r = res[(ln, h, v, u)]
                        st, bd = r["stats"], r["budget"]
                        ts = sorted(st["tail_sizes"].items(), key=lambda kv: -kv[1])[:3]
                        print(f"   diag {ln} H {h} {v:7s} {u:2d}u: wall {r['wall']:7.2f} s | first turns {st['first_turns']:.0f}, lone "
                              f"{st['lone_first']:.2f} (conv0 {st['lone_conv0']:.2f}, conv1 {st['lone_conv1']:.2f}) | first-turn "
                              f"1-part SP passes {st['first_1p']:.2f} ({st['first_1p_rows']:.0f} rows, {st['first_1p_ms']:.0f} ms), "
                              f"lone tails {st['lone_tail']:.2f} ({st['lone_tail_rows']:.0f} rows; sizes {[(s, round(n, 2)) for s, n in ts]}) "
                              f"of {st['first_rows']:.0f} first-turn rows | later 1-part SP {st['later_1p']:.1f} "
                              f"({st['later_1p_ms']:.0f} ms) | halved first {st['halved_first']:.2f} later {st['halved_later']:.1f} | "
                              f"even {st['even_n']:.2f} | wave {bd['first_wave']:.2f} s | TTFT p90 first {r['ttft_first']:.2f} later {r['ttft_later']:.3f}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
