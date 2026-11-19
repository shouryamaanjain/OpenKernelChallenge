"""b114 case D (rig-only): later turns of a conversation and short first turns, the cases a naive unread-work port
breaks; record what a rig server answers, or compare two recordings.

    python3 turns_client.py record OUT.json [--port 30000] [--new 64]
    python3 turns_client.py diff A.json B.json
Sequence (token prompts, greedy, ignore_eos; "+" = one /generate call holding several prompts, prefilled together):
  T1a      conversation 1, first turn of 9,000 tokens                     (passes of 3 parts at the rig's scale)
  T1b      conversation 1, later turn: T1a + its answer + 753 new tokens  (prefix hit; drafter window crosses the
                                                                           old prompt's end)
  S1a      conversation 2, first turn of 1,500 tokens                     (shorter than the drafter window)
  S1b      conversation 2, later turn: S1a + answer + 753 new
  M        conversation 3 first turn of 6,000 tokens; then ITS later turn (+753) together with a NEW 9,000-token
           first turn in one call: one pass holds a later turn's rows (a prompt end) and a long prompt's head
  T1c      conversation 1 again: T1b + its answer + 753 new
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


def ask(port, prompts, new):
    body = {"input_ids": prompts if len(prompts) > 1 else prompts[0],
            "sampling_params": {"max_new_tokens": new, "temperature": 0, "ignore_eos": True},
            "return_logprob": True, "top_logprobs_num": 3}
    r = post(port, body)
    rs = r if isinstance(r, list) else [r]
    out = []
    for ri in rs:
        meta = ri["meta_info"]
        top = meta.get("output_top_logprobs") or []
        out.append({"output_ids": ri.get("output_ids") or [t[1] for t in meta.get("output_token_logprobs", [])],
                    "cached": meta.get("cached_tokens"), "prompt": meta.get("prompt_tokens"),
                    "first_top": [[t[1], t[0]] for t in top[0]] if top else []})
    return out


def record(a):
    rng = random.Random(1140)
    tok = lambda n: [rng.randrange(1000, 150000) for _ in range(n)]
    recs = []

    def run(names, prompts):
        res = ask(a.port, prompts, a.new)
        for name, r in zip(names, res):
            r["name"] = name
            recs.append(r)
            print(f"{name}: prompt {r['prompt']} cached {r['cached']} out {r['output_ids'][:6]}")
        sys.stdout.flush()
        return res

    t1a = tok(9000)
    (r,) = run(["T1a"], [t1a])
    t1b = t1a + r["output_ids"] + tok(753)
    (r,) = run(["T1b"], [t1b])
    t1c = t1b + r["output_ids"] + tok(753)
    s1a = tok(1500)
    (r,) = run(["S1a"], [s1a])
    run(["S1b"], [s1a + r["output_ids"] + tok(753)])
    m1 = tok(6000)
    (r,) = run(["M1a"], [m1])
    run(["M1b", "M2a"], [m1 + r["output_ids"] + tok(753), tok(9000)])
    run(["T1c"], [t1c])
    json.dump(recs, open(a.out, "w"))


def diff(a):
    x, y = json.load(open(a.a)), json.load(open(a.b))
    ok = len(x) == len(y) and len(x) > 0
    for ra, rb in zip(x, y):
        same = ra["output_ids"] == rb["output_ids"]
        ta, tb = dict(ra["first_top"]), dict(rb["first_top"])
        gap = max((abs(ta[k] - tb[k]) for k in set(ta) & set(tb)), default=float("nan"))
        ok &= same
        print(f"{ra['name']}: prompt {ra['prompt']} cached a/b {ra['cached']}/{rb['cached']} outputs "
              f"{'equal' if same else 'DIFFER'} ({len(ra['output_ids'])} tokens) max |dlogprob| first token {gap:.3g}")
    print("TURNS SCENARIO", "PASS" if ok else "FAIL")


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
r = sub.add_parser("record"); r.add_argument("out"); r.add_argument("--port", type=int, default=30000)
r.add_argument("--new", type=int, default=64)
d = sub.add_parser("diff"); d.add_argument("a"); d.add_argument("b")
args = ap.parse_args()
record(args) if args.cmd == "record" else diff(args)
