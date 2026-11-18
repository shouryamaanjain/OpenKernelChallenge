"""Record what a rig server answers for fixed token prompts, or compare two recordings.

    python sp_compare.py record OUT.json [--port 30000] [--lengths 300,5000,9000] [--new 24]
    python sp_compare.py diff A.json B.json
Run `record` inside okc-serve against two launches of the same model (for example with and
without --enable-layernorm-sp). Dummy weights are seeded per parameter, so the two launches hold
the same model and may differ only by floating-point summation order: `diff` reports the
first-token top-k log-probability gaps and how long the greedy continuations agree.
"""
import argparse
import json
import random
import sys
import time
import urllib.request


def post(port, path, body, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def record(args):
    out = []
    for spec in args.lengths.split(","):
        # "KxN": one request carrying K prompts of N tokens, which the scheduler prefills as one batch
        k, n = (int(v) for v in spec.split("x")) if "x" in spec else (1, int(spec))
        rng = random.Random(1000 + n + 7919 * k)
        batch = [[rng.randrange(1000, 150000) for _ in range(n)] for _ in range(k)]
        t0 = time.time()
        r = post(args.port, "/generate", {
            "input_ids": batch if k > 1 else batch[0],
            "sampling_params": {"max_new_tokens": args.new, "temperature": 0, "ignore_eos": True},
            "return_logprob": True, "top_logprobs_num": 5,
        })
        dt = time.time() - t0
        if k > 1:
            for i, ri in enumerate(r):
                meta = ri["meta_info"]
                top = meta.get("output_top_logprobs") or []
                out.append({"n": n * 1000 + i, "output_ids": ri.get("output_ids") or [t[1] for t in meta.get("output_token_logprobs", [])],
                            "first_top": [[t[1], t[0]] for t in top[0]] if top else [],
                            "token_logprobs": [[t[1], t[0]] for t in meta.get("output_token_logprobs", [])],
                            "prompt_tokens": meta.get("prompt_tokens"), "cached_tokens": meta.get("cached_tokens"), "seconds": round(dt, 2)})
            print(f"batch {k}x{n}: {dt:.1f}s out={[o['output_ids'][:3] for o in out[-k:]]}")
            sys.stdout.flush()
            continue
        meta = r["meta_info"]
        top = meta.get("output_top_logprobs") or []
        rec = {
            "n": n,
            "output_ids": r.get("output_ids") or [t[1] for t in meta.get("output_token_logprobs", [])],
            "first_top": [[t[1], t[0]] for t in top[0]] if top else [],
            "token_logprobs": [[t[1], t[0]] for t in meta.get("output_token_logprobs", [])],
            "prompt_tokens": meta.get("prompt_tokens"), "cached_tokens": meta.get("cached_tokens"),
            "seconds": round(dt, 2),
        }
        out.append(rec)
        print(f"n={n} prompt={rec['prompt_tokens']} cached={rec['cached_tokens']} {dt:.1f}s "
              f"out={rec['output_ids'][:8]} first_top={[(i, round(v, 4)) for i, v in rec['first_top'][:3]]}")
        sys.stdout.flush()
    json.dump(out, open(args.out, "w"))


def diff(args):
    a, b = json.load(open(args.a)), json.load(open(args.b))
    ok = True
    for ra, rb in zip(a, b):
        ta, tb = dict(ra["first_top"]), dict(rb["first_top"])
        common = set(ta) & set(tb)
        gap = max((abs(ta[k] - tb[k]) for k in common), default=float("nan"))
        same = 0
        for x, y in zip(ra["output_ids"], rb["output_ids"]):
            if x != y:
                break
            same += 1
        first_same = ra["output_ids"][:1] == rb["output_ids"][:1]
        ok &= first_same and len(common) >= 4 and gap < args.tol
        # the generated tokens' own log-probabilities over the common prefix (decode steps; the first is the prefill's)
        la, lb = ra.get("token_logprobs") or [], rb.get("token_logprobs") or []
        dgap = max((abs(x[1] - y[1]) for x, y in list(zip(la, lb))[1:same]), default=float("nan"))
        print(f"n={ra['n']:6d}  first token same: {first_same}  top-5 overlap: {len(common)}/5  "
              f"max |dlogprob|: {gap:.5f}  greedy prefix: {same}/{len(ra['output_ids'])}  "
              f"max |dlogprob| of the decode tokens on it: {dgap:.5f}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("out")
    r.add_argument("--port", type=int, default=30000)
    r.add_argument("--lengths", default="300,5000,9000")
    r.add_argument("--new", type=int, default=24)
    d = sub.add_parser("diff")
    d.add_argument("a")
    d.add_argument("b")
    d.add_argument("--tol", type=float, default=0.05)
    args = ap.parse_args()
    record(args) if args.cmd == "record" else diff(args)


if __name__ == "__main__":
    main()
