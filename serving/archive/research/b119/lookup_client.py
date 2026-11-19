"""b119 L1 client (rig-only): fixed greedy requests for the lookup-substitution pair, recorded or compared.

    python3 lookup_client.py record OUT.json [--port 30000] [--drafts DIR] [--new 160] [--turn-new 96]
    python3 lookup_client.py diff A.json B.json [--tag "a vs c"]
Calls, in order (token prompts; greedy unless said, ignore_eos, logprobs with the top 2 of every output token;
requests of one call are prefilled and decoded together, which keeps the rig's real-acceptance run inside a slot):
  1. F1-F5: 12,300 / 9,000 / 4,500 / 4,500 / 300 random tokens
  2. R1 a 200-token block x 20 + its first 40 tokens; R2 a 1,000-token block x 6 + its first 100; C1 40 lines of 30
     tokens + half of line 7; C2 100 lines of 60 + half of line 42; C3 20 lines, the same 20 again (one changed) up
     to line 12 + a third of line 12 (prompts ending inside earlier text: the reply should continue it)
  3. L1 (20,000 tokens: a long history), T1a 9,000, S1a 1,500, M1a 6,000 (first turns)
  4. T1b, S1b, M1b (each = first turn + answer + 753 new: cached prefix) with M2a, a NEW 9,000-token prompt
  5. T1c = T1b + answer + 753 new
  6. A1 streamed (5,000 tokens, 2,000 to go), aborted after ~24 chunks via /abort_request; then A2 (3,000 tokens,
     64 new: a new request in the freed slot); A1 is not compared (where it stops depends on timing)
  7. G1 greedy with X1 sampled (temperature 0.8, seed 7); only G1 is compared
  8. V1 (logit_bias), V2 (frequency_penalty 0.5), V3 (stop string that never occurs), temperature 0, copy-heavy, in
     one batch: the candidate must not substitute there; then V3n = V3's prompt without the stop, alone (same reply)
  9. H1 / H2: /v1/chat/completions with input_ids (C1's and T1a's prompts), temperature 0, ignore_eos, alone: the
     replies must equal C1's / T1a's (--short: twins of R1 and C1)
With --drafts DIR (the B119_DRAFTS dir of the server), every call records how many verify steps rank 0 had dumped
before and after it, so research/b119/lookup_steps.py can attribute steps to calls. Prompts are saved too.
"""
import argparse
import json
import os
import random
import struct
import sys
import time
import urllib.request


def post(port, path, body, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    # /abort_request answers with an empty body
    return json.loads(raw) if raw.strip() else None


def steps_so_far(d):
    if not d:
        return None
    p = os.path.join(d, "rank0.bin")
    if not os.path.exists(p):
        return 0
    n, data = 0, open(p, "rb").read()
    i = 0
    while i + 4 <= len(data):
        (k,) = struct.unpack_from("<i", data, i)
        if i + 4 + 8 * k > len(data):
            break
        i += 4 + 8 * k
        n += 1
    return n


def params(new, **kw):
    return {"max_new_tokens": new, "temperature": 0, "ignore_eos": True, **kw}


def unpack(r):
    meta = r["meta_info"]
    top = meta.get("output_top_logprobs") or []
    return {"output_ids": r.get("output_ids") or [t[1] for t in meta.get("output_token_logprobs", [])],
            "logprobs": [t[0] for t in meta.get("output_token_logprobs", [])],
            "top2": [[[x[1], x[0]] for x in (step or [])[:2]] for step in top],
            "cached": meta.get("cached_tokens"), "prompt_len": meta.get("prompt_tokens"),
            "finish": json.dumps(meta.get("finish_reason")), "completion_tokens": meta.get("completion_tokens")}


def record(a):
    rng = random.Random(1190)
    tok = lambda n: [rng.randrange(1000, 150000) for _ in range(n)]
    calls = []

    def call(names, prompts, news, sampling=None, compare=None):
        before = steps_so_far(a.drafts)
        t0 = time.time()
        sp = [params(n) for n in news]
        if sampling:
            for i, extra in sampling.items():
                sp[i] = {**sp[i], **extra}
        body = {"input_ids": prompts if len(prompts) > 1 else prompts[0],
                "sampling_params": sp if len(prompts) > 1 else sp[0],
                "return_logprob": True, "top_logprobs_num": 2}
        r = post(a.port, "/generate", body)
        rs = r if isinstance(r, list) else [r]
        time.sleep(0.5)
        after = steps_so_far(a.drafts)
        reqs = []
        for i, (name, ids, ri) in enumerate(zip(names, prompts, rs)):
            rec = {"name": name, "prompt": ids, **unpack(ri), "compare": compare is None or i in compare}
            reqs.append(rec)
            print(f"{name}: prompt {len(ids)} cached {rec['cached']} out {rec['output_ids'][:6]} ({time.time() - t0:.1f}s)")
        sys.stdout.flush()
        calls.append({"names": names, "steps": [before, after], "reqs": reqs})
        # written after every call: a later failure keeps what was recorded
        json.dump({"calls": calls, "drafts": a.drafts, "complete": False}, open(a.out, "w"))
        return [x["output_ids"] for x in reqs]

    def chat(name, ids, new, twin):
        """One /v1/chat/completions request with ``input_ids`` (temperature 0, ignore_eos), alone; its reply must
        equal its /generate twin's. Output ids come back through sglext."""
        before = steps_so_far(a.drafts)
        body = {"model": "default", "messages": [{"role": "user", "content": "x"}], "input_ids": ids,
                "temperature": 0, "max_completion_tokens": new, "ignore_eos": True,
                "return_output_ids_in_sglext": True}
        try:
            r = post(a.port, "/v1/chat/completions", body)
            def find(x):  # the output ids sit in an sglext block (top level or per choice)
                if isinstance(x, dict):
                    ids = x.get("output_ids")
                    if isinstance(ids, list) and ids and isinstance(ids[0], list):
                        ids = ids[0]  # sglext: one list per choice
                    if isinstance(ids, list) and ids and isinstance(ids[0], int):
                        return ids
                    for v in x.values():
                        got = find(v)
                        if got:
                            return got
                elif isinstance(x, list):
                    for v in x:
                        got = find(v)
                        if got:
                            return got
                return None

            out = find(r) or []
            err = None if out else json.dumps(r)[:1500]
            fin, ntok = json.dumps(r["choices"][0].get("finish_reason")), (r.get("usage") or {}).get("completion_tokens")
        except Exception as error:
            out, err, fin, ntok = [], str(error)[:500], None, None
        time.sleep(0.5)
        rec = {"name": name, "prompt": ids, "output_ids": out, "logprobs": [], "top2": [], "cached": None,
               "prompt_len": len(ids), "compare": True, "twin": twin, "error": err, "finish": fin,
               "completion_tokens": ntok}
        calls.append({"names": [name], "steps": [before, steps_so_far(a.drafts)], "reqs": [rec] if out else [],
                      **({"error": err} if err else {})})
        json.dump({"calls": calls, "drafts": a.drafts, "complete": False}, open(a.out, "w"))
        print(f"{name} (chat, twin of {twin}): {len(out)} output ids {out[:6]}" + (f"; ERROR {err[:200]}" if err else ""))
        sys.stdout.flush()

    nl = 10  # lines end in a newline-like id

    def lined(n, width, cut_line, cut):
        lines = [tok(width) for _ in range(n)]
        return sum((x + [nl] for x in lines), []) + lines[cut_line][:cut]

    if a.sim:
        # simulated acceptance (fixed token 100): replies turn periodic, so the lookup substitutes on every later step
        s1, s2, s3 = tok(2000), tok(5000), tok(9000)
        call(["S1"], [s1], [a.new])
        call(["S2"], [s2], [a.new])
        call(["S3"], [s3], [a.new])
        call(["B1", "B2", "B3", "B4"], [tok(3000) for _ in range(4)], [a.new] * 4)
        chat("H1", s1, a.new, "S1")
        chat("H2", s2, a.new, "S2")
        json.dump({"calls": calls, "drafts": a.drafts, "complete": True}, open(a.out, "w"))
        return
    # 1. five plain prompts in one call
    f_prompts = [tok(12300), tok(9000), tok(4500), tok(4500), tok(300)]
    if not a.short:
        call(["F1", "F2", "F3", "F4", "F5"], f_prompts, [a.new] * 5)
    # 2. five copy-heavy prompts in one call (all greedy: substitution may act)
    blk1, blk2 = tok(200), tok(1000)
    c3 = [tok(25) for _ in range(20)]
    c3b = list(c3)
    c3b[5] = tok(25)
    rc = [blk1 * 20 + blk1[:40], blk2 * 6 + blk2[:100], lined(40, 30, 7, 15), lined(100, 60, 42, 30),
          sum((x + [nl] for x in c3 + c3b[:12]), []) + c3[12][:10]]
    call(["R1", "R2", "C1", "C2", "C3"], rc, [a.new] * 5)
    if a.short:
        # dummy-weight runs: the copy prompts, a later turn with a cached prefix, then the veto group
        blk1, blk2 = tok(200), tok(1000)
        rc = [blk1 * 20 + blk1[:40], blk2 * 6 + blk2[:100], lined(40, 30, 7, 15), lined(100, 60, 42, 30)]
        call(["R1", "R2", "C1", "C2"], rc, [a.turn_new] * 4)
        t1a = tok(9000)
        o = call(["T1a"], [t1a], [a.turn_new])
        call(["T1b"], [t1a + o[0] + tok(753)], [a.turn_new])
        v3 = lined(40, 30, 13, 15)
        call(["V1", "V2", "V3"], [lined(40, 30, 9, 15), lined(40, 30, 11, 15), v3], [a.new] * 3,
             sampling={0: {"logit_bias": {"1000": 2.0}}, 1: {"frequency_penalty": 0.5},
                       2: {"stop": ["zzzz-never-occurs"]}})
        call(["V3n"], [v3], [a.new])
        chat("H1", rc[0], a.turn_new, "R1")
        chat("H2", rc[2], a.turn_new, "C1")
        json.dump({"calls": calls, "drafts": a.drafts, "complete": True}, open(a.out, "w"))
        return
    # 3. first turns: a 20,000-token prompt (long history) with three conversations' first turns
    blk = tok(2000)
    t1a, s1a, m1a = tok(9000), tok(1500), tok(6000)
    o = call(["L1", "T1a", "S1a", "M1a"], [tok(16000) + blk * 2, t1a, s1a, m1a], [a.turn_new] * 4)
    # 4. later turns (cached prefixes) together with a NEW 9,000-token prompt
    t1b = t1a + o[1] + tok(753)
    o2 = call(["T1b", "S1b", "M1b", "M2a"], [t1b, s1a + o[2] + tok(753), m1a + o[3] + tok(753), tok(9000)],
              [a.turn_new] * 4)
    call(["T1c"], [t1b + o2[0] + tok(753)], [a.turn_new])
    # 5. an aborted request, then a new one in its slot
    a1 = tok(5000)
    body = {"input_ids": a1, "sampling_params": params(2000), "stream": True, "rid": "b119-abort-1"}
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    chunks = 0
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            if line.startswith(b"data:"):
                chunks += 1
                if chunks >= 24:
                    break
        post(a.port, "/abort_request", {"rid": "b119-abort-1"})
    time.sleep(3)
    print(f"A1: streamed {chunks} chunks, aborted")
    call(["A2"], [tok(3000)], [64])
    # 6. a greedy request batched with a sampled one (only the greedy one is compared)
    call(["G1", "X1"], [tok(2000), tok(2000)], [a.turn_new, a.turn_new],
         sampling={1: {"temperature": 0.8, "sampling_seed": 7}}, compare={0})
    # 7. veto checks (candidate: no substitution unless the verify is a plain greedy argmax): copy-heavy prompts,
    # temperature 0, one with a logit bias and one with a frequency penalty, in a batch of their own
    v3 = lined(40, 30, 13, 15)
    try:
        call(["V1", "V2", "V3"], [lined(40, 30, 9, 15), lined(40, 30, 11, 15), v3], [a.new] * 3,
             sampling={0: {"logit_bias": {"1000": 2.0}}, 1: {"frequency_penalty": 0.5},
                       2: {"stop": ["zzzz-never-occurs"]}})
    except Exception as error:  # a sampling feature the server refuses: recorded, not fatal
        print(f"V1+V2+V3: request failed: {str(error)[:200]}")
        calls.append({"names": ["V1", "V2", "V3"], "steps": [None, None], "reqs": [], "error": str(error)[:500]})
    # V3's prompt without the stop string, alone: its reply must equal V3's
    call(["V3n"], [v3], [a.new])
    # 9. the chat route with input_ids: twins of C1 and T1a (alone), replies must equal theirs
    chat("H1", rc[2], a.new, "C1")
    chat("H2", t1a, a.turn_new, "T1a")
    json.dump({"calls": calls, "drafts": a.drafts, "complete": True}, open(a.out, "w"))


def diff(a):
    x, y = json.load(open(a.a)), json.load(open(a.b))
    ra = {r["name"]: r for c in x["calls"] for r in c["reqs"] if r["compare"]}
    rb = {r["name"]: r for c in y["calls"] for r in c["reqs"] if r["compare"]}
    names = [n for n in ra if n in rb]
    only = sorted(set(ra) ^ set(rb))
    ok = len(names) > 0
    if only:
        print(f"requests in one recording only (not compared): {only}")
    for p, q in ((ra[n], rb[n]) for n in names):
        same = p["output_ids"] == q["output_ids"] and p["prompt"] == q["prompt"]
        n = min(len(p["logprobs"]), len(q["logprobs"]))
        dl = max((abs(p["logprobs"][i] - q["logprobs"][i]) for i in range(n)), default=float("nan"))
        line = (f"{p['name']}: prompt {len(p['prompt'])} cached {p['cached']}/{q['cached']} outputs "
                f"{'equal' if same else 'DIFFER'} ({len(p['output_ids'])} tokens), max |dlogprob| {dl:.3g}")
        if not same:
            k = next((i for i, (s, t) in enumerate(zip(p["output_ids"], q["output_ids"])) if s != t),
                     min(len(p["output_ids"]), len(q["output_ids"])))
            top = p["top2"][k] if k < len(p["top2"]) else []
            margin = top[0][1] - top[1][1] if len(top) == 2 else float("nan")
            topq = q["top2"][k] if k < len(q["top2"]) else []
            margin_q = topq[0][1] - topq[1][1] if len(topq) == 2 else float("nan")
            line += (f"; first differing token {k}: {p['output_ids'][k] if k < len(p['output_ids']) else '-'} vs "
                     f"{q['output_ids'][k] if k < len(q['output_ids']) else '-'}; top-2 margin there (logprob gap) "
                     f"{margin:.4g} in A, {margin_q:.4g} in B; A top2 {top}, B top2 {topq}")
        ok &= same
        print(line)
    print(f"LOOKUP ANSWERS {a.tag}:", "PASS" if ok else "FAIL")


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
r = sub.add_parser("record")
r.add_argument("out"); r.add_argument("--port", type=int, default=30000); r.add_argument("--drafts")
r.add_argument("--new", type=int, default=160); r.add_argument("--turn-new", type=int, default=96)
r.add_argument("--sim", action="store_true", help="3 single requests, a batch of 4, 2 chat twins (simulated acceptance)")
r.add_argument("--short", action="store_true", help="copy prompts, one later turn, the veto group (dummy-weight runs)")
d = sub.add_parser("diff")
d.add_argument("a"); d.add_argument("b"); d.add_argument("--tag", default="")
args = ap.parse_args()
record(args) if args.cmd == "record" else diff(args)
