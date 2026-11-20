"""wave-sim (b127): flags-only prefill layouts near layout D in the calibrated scheduler model. CPU only.

    PYTHONDONTWRITEBYTECODE=1 python3 layout_sim.py [--quick]

Model = research/b86/sched_sim_pl.py (copied here, + a per-pass cost hook and varied first-turn lengths) with the
joint calibration's check-3 parameters (research/b36/calibration_joint_v2.json), and a pass cost that knows the
tree's part rule (layernorm_sp.py: part = flag, cuts every part rows, a last part under 4,096 rows joins the one
before, at most 8 parts):
    k >= 2 parts:            SP0P + rows * SP1P * REL[k, part] + PF * k + ATT * att / 1000
    k = 1, rows >= 20,480:   SP0P + rows * SP1P * REL1 + PF + ATT * att / 1000     (an unpipelined big pass)
    otherwise:               the calibration's SP / SM lines (later-turn batches; the same in every layout)
REL = the pipeline simulator's ms per layer per 16,384 rows at judge-like settings (fence 0.25 ms, +0.5 ms
compute; lag 1 = the tree's staggered start; async_f0.25_u0.5.out here) over layout D's 6.71. PF = a fixed cost per
part (log Nov 17 09:55: ~0.4 ms per part-layer x 62 = 24.8 ms). SP0P = a fixed cost per pass (bound ~45 ms,
-10..130, log Nov 18 07:30). SP1P is fitted so that the 32-user rung equals the Nov 19 scored run (34,866).
"""
import argparse
import json
import math
import sys

sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b127/wave-sim")
import sched_sim_pl as m  # noqa: E402

CAL = json.load(open("/home/ubuntu/okc-work/serving/research/b36/calibration_joint_v2.json"))["members"][0]["check3"]
JUDGE = json.load(open("/home/ubuntu/okc-work/serving/rig/logs/judge-8fe555e7.json"))
JUDGE = JUDGE.get("result") or JUDGE
RUNG = {g["concurrency"]: g for g in JUDGE["rungs"]}
ACC = {u: RUNG[u]["acceptance"] for u in RUNG}
LOADS = (1, 4, 16, 32)

# ms per layer per 16,384 rows, lag 1, fence 0.25, u-compute 0.5 (async_f0.25_u0.5.out); key (parts, part rows)
SIM = {(3, 16384): 6.71, (4, 12288): 6.69, (2, 24576): 7.50, (3, 13656): 6.71, (2, 20480): 7.53, (4, 10240): 6.70,
       (2, 16384): 7.59, (3, 10928): 6.72, (4, 8192): 6.70}
SIM_SYNC = 10.56


def cuts(rows, part):
    p = part * -(-rows // (part * 8))
    return [c for c in range(p, rows, p) if rows - c >= 4096]


def rel(k, part, cap_discount):
    """Per-row cost of a k-part pass of `part`-row parts relative to layout D's three 16,384-row parts."""
    if (k, part) in SIM:
        v = SIM[(k, part)]
    else:  # a remainder pass: the same number of parts of the nearest simulated size
        cands = [(abs(pp - part), vv) for (kk, pp), vv in SIM.items() if kk == min(k, 4) or (k >= 3 and kk >= 3)]
        v = min(cands)[1]
    r = v / SIM[(3, 16384)]
    return 1 + (r - 1) * (2 / 3 if cap_discount and r > 1 else 1)


def make_cost(part, rel1, cap_discount):
    def cost(rows, att, p):
        a = p["ATT"] * att / 1000
        if rows >= p["SP_MIN"]:
            k = 1 + len(cuts(rows, part))
            if k >= 2:
                return p["SP0P"] + rows * p["SP1P"] * rel(k, part, cap_discount) + p["PF"] * k + a
            if rows >= 20480:
                return p["SP0P"] + rows * p["SP1P"] * rel1 + p["PF"] + a
            return p["SP0"] + p["SP1"] * rows + a
        return p["SM0"] + p["SM1"] * rows + a
    return cost


def params(chunk, part, sp1p, sp0p, pf, slots=12, first_v=0.0, rel1=1.16, cap=False):
    p = dict(CAL)
    p.update(CHUNK=chunk, SP0P=sp0p, SP1P=sp1p, PF=pf, SLOTS=slots, FIRST_V=first_v,
             COST=make_cost(part, rel1, cap))
    return p


def run(u, p, seeds):
    q = dict(p)
    q["ACC"] = ACC[u]
    return m.run(u, q, seeds=seeds)


def fit(sp0p, pf, first_v, seeds, target=RUNG[32]["tok_s_per_gpu"]):
    lo, hi = 0.010, 0.060
    for _ in range(16):
        mid = (lo + hi) / 2
        t = run(32, params(49152, 16384, mid, sp0p, pf, first_v=first_v), seeds)["tput"]
        lo, hi = (lo, mid) if t < target else (mid, hi)
    return (lo + hi) / 2


# ---- score: rig/analysis/score_predict.py's frontier model on the Nov 19 scored run, bias-corrected
def read_curve(points, x):
    pts = sorted(points, reverse=True)
    if x >= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x1 <= x <= x0:
            f = math.log(x0 / x) / math.log(x0 / x1)
            return y0 * (y1 / y0) ** f
    return pts[-1][1]


OURS = {g["concurrency"]: (g["tok_s_per_user_e2e"], g["tok_s_per_gpu"]) for g in JUDGE["rungs"]}
STOCK = {pt["concurrency"]: (pt["tok_s_per_user"], pt["stock_tok_s_per_gpu"]) for pt in JUDGE["frontier"]["points"]}


def score(scale):
    ours = {c: (v[0] * scale.get(c, 1.0), v[1] * scale.get(c, 1.0)) for c, v in OURS.items()}
    s = math.exp(sum(math.log(read_curve(list(ours.values()), STOCK[c][0]) / STOCK[c][1]) for c in STOCK) / 4)
    s0 = math.exp(sum(math.log(read_curve(list(OURS.values()), STOCK[c][0]) / STOCK[c][1]) for c in STOCK) / 4)
    return s * JUDGE["frontier"]["score"] / s0


# ---- memory, GB over stock, relative to layout D's -7.9 (full run, Nov 19)
GIB = 1024 ** 3


def outboxes_gb(maxrows, part):
    pr = part * -(-maxrows // (part * 8))
    parts = -(-maxrows // pr)
    return parts * 2 * (2 * (pr + 4096) * 8192) / 1e9


def mem_reading(chunk, maxpref, part):
    """D's reading + outboxes + pass bound (160 KiB a row of max(chunk, max-prefill)) + drafter buffer
    (537 -> 805 MB for 32,768 -> 49,152 rows: 16.4 KB a row) + live need above the bound (taps 80 KB a row of the
    pass + ~160 KB a row of one part, fitted to the 130-139 KB a row of D / A3)."""
    rows = max(chunk, maxpref)
    d_out = outboxes_gb(rows, part) - outboxes_gb(49152, 16384)
    d_bound = (rows - 49152) * 160 * 1024 / 1e9
    d_draft = (rows - 49152) * 16.4e3 / 1e9
    live = (80e3 * chunk + 160e3 * part * -(-chunk // (part * 8))) / 1e9
    bound = rows * 160 * 1024 / 1e9
    d_over = max(0.0, live - bound) - max(0.0, (80e3 * 49152 + 160e3 * 16384) / 1e9 - 49152 * 160 * 1024 / 1e9)
    return -7.9 + d_out + d_bound + d_draft + d_over, live / bound


LAYOUTS = [  # name, chunk, part
    ("D (tonight)", 49152, 16384),
    ("49152 / 12288 (4 parts)", 49152, 12288),
    ("49152 / 24576 (2 parts)", 49152, 24576),
    ("40960 / 13656 (3 parts)", 40960, 13656),
    ("40960 / 20480 (2 parts)", 40960, 20480),
    ("40960 / 10240 (4 parts)", 40960, 10240),
    ("32768 / 16384 (2 parts)", 32768, 16384),
    ("32768 / 10928 (3 parts)", 32768, 10928),
    ("32768 / 8192 (4 parts)", 32768, 8192),
    ("52416 / 17472 (3 parts, taps at 99.97% of 2^31)", 52416, 17472),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    seeds = (0, 1, 2) if a.quick else (0, 1, 2, 3, 4, 5)
    for first_v in (0.0, 0.3):
        for sp0p, pf, cap in ((10.0, 24.8, False), (45.0, 24.8, False), (10.0, 0.0, False), (10.0, 50.0, False),
                              (100.0, 24.8, False), (45.0, 24.8, True)):
            if first_v and (sp0p, pf, cap) != (45.0, 24.8, False):
                continue
            sp1p = fit(sp0p, pf, first_v, seeds)
            print(f"\n=== first-turn spread +-{first_v:.0%}; SP0P {sp0p} ms/pass, PF {pf} ms/part, power-cap discount "
                  f"{cap}: fitted SP1P {sp1p:.5f} ms/row ({sp1p * 16384 / 62:.2f} ms per layer per 16,384 rows + "
                  f"{pf / 62:.2f} ms per part-layer)")
            ref = {}
            for name, chunk, part in LAYOUTS:
                p = params(chunk, part, sp1p, sp0p, pf, first_v=first_v, cap=cap)
                out = {u: run(u, p, seeds) for u in LOADS}
                if not ref:
                    ref = out
                    print("  D in the model v the judge (Nov 19 scored): " + "; ".join(
                        f"{u}u tput {out[u]['tput']:.0f} / {RUNG[u]['tok_s_per_gpu']:.0f} (x{out[u]['tput'] / RUNG[u]['tok_s_per_gpu']:.3f}), "
                        f"TTFT1 p90 {out[u]['ttft_first']:.2f} / {RUNG[u]['ttft_first_p90_s']:.2f} s, "
                        f"wave {out[u]['budget']['first_wave'] / out[u]['wall']:.0%}" for u in LOADS))
                sc = {u: out[u]["tput"] / ref[u]["tput"] for u in LOADS}
                s = score(sc)
                mem, fill = mem_reading(chunk, chunk, part)
                print(f"  {name:48s} " + " ".join(f"{u}u x{sc[u]:.4f}" for u in LOADS) +
                      f" | TTFT1 32u {out[32]['ttft_first']:.1f} s (x{out[32]['ttft_first'] / ref[32]['ttft_first']:.3f})"
                      f" 16u {out[16]['ttft_first']:.1f} | score {s:.4f} ({s / JUDGE['frontier']['score'] - 1:+.2%})"
                      f" | mem {mem:+.1f} GB (live/bound {fill:.2f})")
            if first_v == 0.0 and (sp0p, pf, cap) == (45.0, 24.8, False):
                for slots in (8, 10, 12, 14, 16):
                    p = params(49152, 16384, sp1p, sp0p, pf, slots=slots, first_v=first_v)
                    o = run(32, p, seeds)
                    sc = {32: o["tput"] / ref[32]["tput"]}
                    print(f"  min-free-slots-delay {slots:2d} (D, 32 users; 16 users never binds at 32 slots): 32u x{sc[32]:.4f}"
                          f" later TTFT p90 {o['ttft_later']:.2f} s, decode mean batch {o['dec_mean_bs']:.1f} | score "
                          f"{score(sc):.4f} ({score(sc) / JUDGE['frontier']['score'] - 1:+.2%})")
    print("\nmax-prefill-tokens above the chunk (D's parts): pass rows unchanged (rem_chunk_tokens is a per-batch budget,"
          " schedule_policy.py:890/943); memory:")
    for mp in (49152, 57344, 65536, 98304):
        mem, _ = mem_reading(49152, mp, 16384)
        print(f"  max-prefill-tokens {mp}: speed x1.000, mem {mem:+.2f} GB (outboxes {outboxes_gb(mp, 16384):.2f} GB)")


if __name__ == "__main__":
    main()
