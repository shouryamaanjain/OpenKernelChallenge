#!/usr/bin/env python3
"""b117 A/B driver (run inside okc-real against research/b117/spec/launch.sh): replays fresh1 turns on the paged
real model WITH DFLASH and logs, per turn, the reply compared with the fresh1 recording and the verify steps.

    python -I /work/serving/research/b117/ab_driver.py --label on --turns t00204/004,t00209/012 \
        [--records /nvme/records/fresh1] [--out /work/serving/research/b117/ab] [--deadline UNIX --turn-est 420]

Each turn sends fresh1's exact prompt token ids to /generate (temperature 0, max_new_tokens = recorded reply
length (220), ignore_eos), so the prompt is identical to the recording run's. One line per turn is appended to
<out>/<label>.jsonl (turns already there are skipped: resumable): output ids, first index differing from the fresh1
reply, spec_verify_ct (verify steps), completion tokens / verify steps, the server's spec_accept_length, wall s.
Exit code 3 = stopped at the deadline.
"""
import argparse
import json
import os
import sys
import time
import urllib.request

from safetensors import safe_open

STATUS = "/work/serving/rig/logs/chain-pl.status"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--turns", default="")
    ap.add_argument("--records", default="/nvme/records/fresh1")
    ap.add_argument("--out", default="/work/serving/research/b117/ab")
    ap.add_argument("--port", type=int, default=30130)
    ap.add_argument("--deadline", type=float, default=0)
    ap.add_argument("--turn-est", type=float, default=420)
    ap.add_argument("--logprobs", action="store_true", help='add "return_logprob": true, "top_logprobs_num": 3')
    ap.add_argument("--probe", default="",
                    help="teacher-forced prefill probes instead of turns: TURN@IDX[@SRC],... = prompt + SRC reply[:IDX+8] "
                         "(SRC = the label whose reply is used, default on), max_new_tokens 1, input top-3 logprobs "
                         "for reply positions IDX-8 .. IDX+7 (the target's own non-speculative distribution)")
    args = ap.parse_args()
    if args.probe:
        return probe(args)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.label}.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            done.add(json.loads(line)["turn"])
    url = f"http://127.0.0.1:{args.port}/generate"
    stopped = False
    for t in [x for x in args.turns.split(",") if x]:
        if t in done:
            print(f"{t}: already in {path}", flush=True)
            continue
        if args.deadline and time.time() + args.turn_est > args.deadline:
            print(f"{t}: deadline reached, stopping", flush=True)
            stopped = True
            break
        conv, turn = t.split("/")
        with safe_open(os.path.join(args.records, conv, turn, "record.safetensors"), framework="np") as f:
            prompt = f.get_tensor("prompt_ids").tolist()
            ref = f.get_tensor("output_ids").tolist()
        body = {"input_ids": prompt,
                "sampling_params": {"temperature": 0, "max_new_tokens": len(ref), "ignore_eos": True},
                "rid": f"b117ab::{args.label}::{conv}::{turn}::{int(time.time())}"}
        if args.logprobs:
            body.update({"return_logprob": True, "top_logprobs_num": 3})
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=4 * 3600) as r:
            resp = json.loads(r.read())
        dt = time.time() - t0
        out = resp.get("output_ids") or []
        mi = resp.get("meta_info", {})
        first_diff = next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b), None)
        if first_diff is None and len(out) != len(ref):
            first_diff = min(len(out), len(ref))
        vct = mi.get("spec_verify_ct")
        n_out = mi.get("completion_tokens") or len(out)
        rec = {"label": args.label, "turn": t, "prompt_len": len(prompt), "n_out": len(out), "identical_to_fresh1": out == ref,
               "first_diff_vs_fresh1": first_diff, "spec_verify_ct": vct,
               "tokens_per_step": round(n_out / vct, 3) if vct else None,
               "spec_accept_length": mi.get("spec_accept_length"), "spec_accept_rate": mi.get("spec_accept_rate"),
               "spec_correct_drafts_histogram": mi.get("spec_correct_drafts_histogram"),
               "wall_s": round(dt, 1), "e2e_latency": mi.get("e2e_latency"), "output_ids": out}
        if args.logprobs:
            rec["output_token_logprobs"] = mi.get("output_token_logprobs")
            rec["output_top_logprobs"] = mi.get("output_top_logprobs")
        with open(path, "a") as fo:
            fo.write(json.dumps(rec) + "\n")
        line = (f"{t} [{args.label}] identical_to_fresh1={rec['identical_to_fresh1']} first_diff={first_diff} "
                f"verify_steps={vct} tok/step={rec['tokens_per_step']} {dt:.0f}s")
        print(line, flush=True)
        try:
            with open(STATUS, "a") as f:
                f.write(f"b117-ab {line} {time.strftime('%H:%M:%S', time.gmtime())}\n")
        except OSError:
            pass
    # b117 urgent: probes queued in <out>/pending_probes.txt run after the turns, in the same server
    pend = os.path.join(args.out, "pending_probes.txt")
    if os.path.exists(pend) and not stopped:
        spec = open(pend).read().strip()
        os.rename(pend, pend + ".taken")
        args.probe, args.label = spec, "probe"
        probe(args)
    sys.exit(3 if stopped else 0)


def probe(args):
    """Teacher-forced prefill of prompt + a run's reply prefix: the target's non-speculative top-3 around IDX."""
    path = os.path.join(args.out, f"{args.label}.jsonl")
    url = f"http://127.0.0.1:{args.port}/generate"
    for spec in [x for x in args.probe.split(",") if x]:
        parts = spec.split("@")
        t, idx = parts[0], int(parts[1])
        src = parts[2] if len(parts) > 2 else "on"
        if args.deadline and time.time() + 200 > args.deadline:
            print(f"probe {spec}: deadline reached, stopping", flush=True)
            sys.exit(3)
        conv, turn = t.split("/")
        with safe_open(os.path.join(args.records, conv, turn, "record.safetensors"), framework="np") as f:
            prompt = f.get_tensor("prompt_ids").tolist()
            ref = f.get_tensor("output_ids").tolist()
        run = None
        for line in open(os.path.join(args.out, f"{src}.jsonl")):
            r = json.loads(line)
            if r["turn"] == t:
                run = r["output_ids"]
        P0 = len(prompt)
        lo, hi = max(0, idx - 8), min(len(run), idx + 8)
        body = {"input_ids": prompt + run[:hi],
                "sampling_params": {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True},
                "return_logprob": True, "top_logprobs_num": 3, "logprob_start_len": P0 + lo - 1,
                "rid": f"b117probe::{conv}::{turn}::{idx}::{int(time.time())}"}
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=3600) as r:
            resp = json.loads(r.read())
        dt = time.time() - t0
        mi = resp.get("meta_info", {})
        rec = {"label": args.label, "turn": t, "probe_idx": idx, "src": src, "prompt_len": P0, "reply_lo": lo,
               "reply_hi": hi, "logprob_start_len": P0 + lo - 1, "run_ids": run[lo:hi], "fresh1_ids": ref[lo:hi],
               "input_token_logprobs": mi.get("input_token_logprobs"), "input_top_logprobs": mi.get("input_top_logprobs"),
               "output_ids": resp.get("output_ids"), "output_top_logprobs": mi.get("output_top_logprobs"),
               "wall_s": round(dt, 1)}
        with open(path, "a") as fo:
            fo.write(json.dumps(rec) + "\n")
        print(f"probe {spec}: {dt:.0f}s, {len(rec['input_top_logprobs'] or [])} input top-3 rows", flush=True)


if __name__ == "__main__":
    main()
