"""CPU only: predict the board score from our four load points with the frontier model.

    python score_predict.py [--base logs/judge-fe6bf0cd.json] [--set 32=26000:18.8] [--scale 1=1.02,4=1.03] [--check logs/judge-XXXX.json ...]

The judge reads our throughput curve (tok/s per GPU against e2e tok/s per user, one point per load) at stock's
per-user speed for each load and divides by stock's throughput; the score is the geometric mean over the loads.
Between two of our points the curve is taken log-log linear (fits the judge's own frontier values of the Nov 14
scored run within 0.4%; linear in seconds per token is off by up to 3%); beyond our slowest point it is flat.
--base    a scored run's JSON: our points, stock's points and the judge's own frontier values (printed as a check
          of the model)
--set     replace our point at a load: USERS=TOK_S_PER_GPU:TOK_S_PER_USER_E2E
--scale   multiply our point at a load (both coordinates): USERS=FACTOR
--check   check-run JSONs: their single rung replaces our point at that load
"""

import argparse
import json
import math


def read_curve(points, x):
    """points: [(tok/s/user, tok/s/GPU)] -> our tok/s/GPU at per-user speed x."""
    pts = sorted(points, reverse=True)  # fastest per-user first
    if x >= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x1 <= x <= x0:
            f = math.log(x0 / x) / math.log(x0 / x1)
            return y0 * (y1 / y0) ** f
    return pts[-1][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/home/ubuntu/okc-work/serving/rig/logs/judge-fe6bf0cd.json")
    ap.add_argument("--set", default="")
    ap.add_argument("--scale", default="")
    ap.add_argument("--check", nargs="*", default=[])
    args = ap.parse_args()
    res = json.load(open(args.base))
    res = res.get("result") or res
    ours = {g["concurrency"]: (g["tok_s_per_user_e2e"], g["tok_s_per_gpu"]) for g in res["rungs"]}
    stock = {p["concurrency"]: (p["tok_s_per_user"], p["stock_tok_s_per_gpu"]) for p in res["frontier"]["points"]}
    judged = {p["concurrency"]: p["tok_s_per_gpu"] for p in res["frontier"]["points"]}
    model = {c: read_curve(list(ours.values()), stock[c][0]) for c in stock}
    print("base: load  ours (tok/s/user, tok/s/GPU)   read at stock's speed: model / judge")
    for c in sorted(stock):
        print(f"  c{c:<2d} {ours[c][0]:7.1f} {ours[c][1]:8.0f}   at {stock[c][0]:6.1f}: {model[c]:8.0f} / {judged[c]:8.0f} ({model[c] / judged[c] - 1:+.1%})")
    base_model = math.exp(sum(math.log(model[c] / stock[c][1]) for c in stock) / len(stock))
    print(f"  model score {base_model:.4f}, judge {res['frontier']['score']:.4f}")
    for path in args.check:
        r = json.load(open(path))
        r = r.get("result") or r
        g = r["rungs"][0]
        ours[g["concurrency"]] = (g["tok_s_per_user_e2e"], g["tok_s_per_gpu"])
        print(f"check {path}: c{g['concurrency']} -> {g['tok_s_per_user_e2e']:.1f} tok/s/user, {g['tok_s_per_gpu']:.0f} tok/s/GPU")
    for kv in filter(None, args.set.split(",")):
        c, v = kv.split("=")
        y, x = v.split(":")
        ours[int(c)] = (float(x), float(y))
    for kv in filter(None, args.scale.split(",")):
        c, f = kv.split("=")
        ours[int(c)] = (ours[int(c)][0] * float(f), ours[int(c)][1] * float(f))
    new = {c: read_curve(list(ours.values()), stock[c][0]) for c in stock}
    score = math.exp(sum(math.log(new[c] / stock[c][1]) for c in stock) / len(stock))
    print("new:  " + "  ".join(f"c{c} {new[c] / stock[c][1]:.3f}" for c in sorted(stock)))
    # The model's bias on the base run is carried over.
    print(f"predicted score {score:.3f} (model), {score * res['frontier']['score'] / base_model:.3f} (bias-corrected)")


if __name__ == "__main__":
    main()
