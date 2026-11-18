"""Requests that reuse a cached prefix inside the drafter's window (tree wt-pl9r skips draft context for prompt rows
outside it): record what a rig server answers, or compare two recordings.

    python3 draft_window_client.py record OUT.json [--port 30000] [--long 9000] [--new 16]
    python3 draft_window_client.py diff A.json B.json
Sequence (token prompts, greedy, one at a time; A is a prompt of --long tokens):
  A        the long prompt                         (its rows before the last ~2,057 get no draft context in pl9r)
  B        A[:3000] + 100 new tokens               (window reaches A's rows without draft context: pl9r prefills ~2,057)
  C        B again                                  (B was kept out of the tree: the same again)
  D        A + 300 new tokens                       (window inside A's tail: cached as usual)
  E        A[:long-1000] + 50 new tokens            (window straddles A's rows with and without draft context)
  F        A[:long-500] + 2500 new tokens           (window entirely in new rows: cached as usual)
  G        C again after everything                  (still answers the same)
`diff`: output ids of every request must be equal; cached tokens are printed for both.
"""
import argparse
import json
import random
import sys
import urllib.request


def post(port, body, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def record(a):
    rng = random.Random(4242)
    tok = lambda n: [rng.randrange(1000, 150000) for _ in range(n)]
    A = tok(a.long)
    b_tail, d_tail, e_tail, f_tail = tok(100), tok(300), tok(50), tok(2500)
    plan = [("A", A), ("B", A[:3000] + b_tail), ("C", A[:3000] + b_tail), ("D", A + d_tail),
            ("E", A[: a.long - 1000] + e_tail), ("F", A[: a.long - 500] + f_tail), ("G", A[:3000] + b_tail)]
    out = []
    for name, ids in plan:
        r = post(a.port, {"input_ids": ids, "sampling_params": {"max_new_tokens": a.new, "temperature": 0, "ignore_eos": True},
                          "return_logprob": True, "top_logprobs_num": 3})
        meta = r["meta_info"]
        top = meta.get("output_top_logprobs") or []
        rec = {"name": name, "prompt": len(ids), "cached": meta.get("cached_tokens"),
               "output_ids": r.get("output_ids") or [t[1] for t in meta.get("output_token_logprobs", [])],
               "first_top": [[t[1], t[0]] for t in top[0]] if top else []}
        out.append(rec)
        print(f"{name}: prompt {rec['prompt']} cached {rec['cached']} out {rec['output_ids'][:6]}")
        sys.stdout.flush()
    json.dump(out, open(a.out, "w"))


def diff(a):
    x, y = json.load(open(a.a)), json.load(open(a.b))
    ok = len(x) == len(y)
    for ra, rb in zip(x, y):
        same = ra["output_ids"] == rb["output_ids"]
        gap = max((abs(dict(ra["first_top"])[k] - dict(rb["first_top"])[k]) for k in set(dict(ra["first_top"])) & set(dict(rb["first_top"]))),
                  default=float("nan"))
        ok &= same
        print(f"{ra['name']}: prompt {ra['prompt']} cached a/b {ra['cached']}/{rb['cached']} outputs {'equal' if same else 'DIFFER'} "
              f"({len(ra['output_ids'])} tokens) max |dlogprob| first token {gap:.3g}")
    print("WINDOW SCENARIO", "PASS" if ok else "FAIL")


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
r = sub.add_parser("record"); r.add_argument("out"); r.add_argument("--port", type=int, default=30000)
r.add_argument("--long", type=int, default=9000); r.add_argument("--new", type=int, default=16)
d = sub.add_parser("diff"); d.add_argument("a"); d.add_argument("b")
args = ap.parse_args()
record(args) if args.cmd == "record" else diff(args)
