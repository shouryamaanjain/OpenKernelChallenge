"""Client for run_tp1.sh / run_tp4.sh (gpu-frontier, Nov 19): /generate with token ids, nsys windows.

    python3 anat_client.py SESSION OUT_PREFIX CTX NB [--later 753,600] [--batches 1,4,16] [--new 129] [--no-nsys]
Untraced: warm-up of every path (later turn, B = 1 / 4 / NB decode) on short prompts, then NB distinct CTX-token
prompts prefilled once (max_new_tokens 1). Traced (one nsys window, session SESSION, output OUT_PREFIX.nsys-rep):
  later turns: for each L in --later, three turns of request 0 that each add L new tokens (the 753-row later-turn
  pass of the judge's workload; 9 output tokens = the pass + 2 verify steps at B = 1);
  decode: for each B in --batches, B concurrent requests on cached prompts (+8 new tokens each), --new output tokens
  (ignore_eos), i.e. ~new / 4 verify steps at batch B (simulated acceptance 4.05).
"""
import argparse
import json
import random
import subprocess
import sys
import threading
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("session")
ap.add_argument("out")
ap.add_argument("ctx", type=int)
ap.add_argument("nb", type=int)
ap.add_argument("--later", default="753")
ap.add_argument("--later-turns", type=int, default=3)
ap.add_argument("--batches", default="1,4,16")
ap.add_argument("--new", type=int, default=129)
ap.add_argument("--warm-ctx", type=int, default=4000)
ap.add_argument("--no-nsys", action="store_true")
ap.add_argument("--ctx0", type=int, default=0, help="prompt 0 (the later turns' conversation) length; 0 = CTX")
ap.add_argument("--interleave", type=int, default=0, help="after the batches: decode at the largest B (--inter-new "
                "tokens) with two later turns of this many rows (prompt NB, prefilled too) posted 0.5 s and 1.3 s in")
ap.add_argument("--inter-new", type=int, default=400)
a = ap.parse_args()
URL = "http://127.0.0.1:30000/generate"
rng = random.Random(5)


def toks(n):
    return [rng.randrange(1000, 150000) for _ in range(n)]


def post(ids, max_new):
    body = {"input_ids": ids, "sampling_params": {"max_new_tokens": max_new, "temperature": 0, "ignore_eos": True}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1200) as r:
        out = json.loads(r.read())
    return time.perf_counter() - t0, out["meta_info"]


def conc(lists, max_new):
    res = [None] * len(lists)

    def one(i):
        res[i] = post(lists[i], max_new)

    ts = [threading.Thread(target=one, args=(i,)) for i in range(len(lists))]
    t0 = time.perf_counter()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return time.perf_counter() - t0, res


def log(msg):
    print(f"{time.strftime('%H:%M:%S', time.gmtime())} {msg}", flush=True)


later = [int(x) for x in a.later.split(",") if x]
batches = [int(x) for x in a.batches.split(",") if x]
# warm-up on short prompts: every shape the window will use
W = [toks(a.warm_ctx) for _ in range(a.nb)]
wext = toks(max(later + [8]) * 2)
post(W[0], 16)
for i, L in enumerate(later):  # a later-turn pass of exactly L rows on a cached prompt, for every L
    post(W[i + 1], 1)
    post(W[i + 1] + wext[:L], 9)
for B in batches:
    conc([W[b] + toks(8) for b in range(B)], 33)
log("warm-up done")
P = [toks(a.ctx0 if (b == 0 and a.ctx0) else a.ctx) for b in range(a.nb + (1 if a.interleave else 0))]
for b in range(len(P)):
    dt, m = post(P[b], 1)
log(f"prefilled {a.nb} prompts of {a.ctx} tokens (prompt 0: {len(P[0])}; last {dt:.2f} s)")
ext = {L: toks(L * a.later_turns) for L in later}
if not a.no_nsys:
    subprocess.run(["nsys", "start", f"--session={a.session}", "-o", a.out, "--force-overwrite=true", "--sample=none",
                    "--cpuctxsw=none"], check=True)
time.sleep(0.5)
marks = []
for L in later:
    for k in range(1, a.later_turns + 1):
        dt, m = post(P[0] + ext[L][: L * k], 9)
        marks.append(("later", L, k, round(dt * 1e3, 1), m.get("cached_tokens"), m["prompt_tokens"]))
        log(f"later turn L={L} k={k}: {dt * 1e3:.1f} ms, prompt {m['prompt_tokens']} cached {m.get('cached_tokens')}")
        time.sleep(0.3)
for B in batches:
    lists = [P[b] + toks(8) for b in range(B)]
    dt, res = conc(lists, a.new)
    done = sum(m["completion_tokens"] for _, m in res)
    marks.append(("decode", B, round(dt * 1e3, 1), done))
    log(f"decode B={B}: {done} tokens in {dt:.2f} s (cached {sum(m.get('cached_tokens') or 0 for _, m in res)})")
    time.sleep(0.5)
if a.interleave:
    B = max(batches)
    iext = toks(a.interleave * 2)
    box = {}
    th = threading.Thread(target=lambda: box.update(r=conc([P[b] + toks(8) for b in range(B)], a.inter_new)))
    t0 = time.perf_counter()
    th.start()
    for k, at in ((1, 0.5), (2, 1.3)):
        time.sleep(max(0.0, at - (time.perf_counter() - t0)))
        dt, m = post(P[len(P) - 1] + iext[: a.interleave * k], 9)
        marks.append(("interleaved later", a.interleave, k, round((time.perf_counter() - t0) * 1e3, 1), round(dt * 1e3, 1)))
        log(f"interleaved later turn k={k} at {time.perf_counter() - t0:.2f} s: {dt * 1e3:.1f} ms, cached {m.get('cached_tokens')}")
    th.join()
    dt, res = box["r"]
    log(f"decode B={B} with interleaved later turns: {sum(m['completion_tokens'] for _, m in res)} tokens in {dt:.2f} s")
time.sleep(1.5)
if not a.no_nsys:
    subprocess.run(["nsys", "stop", f"--session={a.session}"], check=True)
print("MARKS " + json.dumps(marks), flush=True)
