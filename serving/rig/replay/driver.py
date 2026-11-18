#!/usr/bin/env python3
"""Replay recorded turns through the replay server, one request at a time (rig-only). Run inside okc-real:
    python -I /work/serving/rig/replay/driver.py --run R --policy model [--corrupt none] [--rep 0]
           [--turns t00001/000,t00002/003 | --limit N] [--port 30210]
Sends each turn's exact recorded prompt ids to /generate (temperature 0, 220 new tokens, ignore_eos)
with rid rp::<run>::<conv>::<turn>::<policy>::<corrupt>::<rep>, checks the generated ids against the
recorded output_ids, and appends one line per turn to /nvme/replay/<run>/<tag>/driver.jsonl.
"""
import argparse
import glob
import json
import os
import time
import urllib.request

from safetensors import safe_open


def turns_under(root):
    return sorted(os.path.relpath(os.path.dirname(p), root) for p in glob.glob(os.path.join(root, "*", "*", "record.safetensors")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="/nvme/records/night1")
    ap.add_argument("--out", default="/nvme/replay")
    ap.add_argument("--run", required=True)
    ap.add_argument("--policy", default="model")
    ap.add_argument("--corrupt", default="none")
    ap.add_argument("--rep", default="0")
    ap.add_argument("--turns", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--port", type=int, default=30210)
    args = ap.parse_args()
    turns = args.turns.split(",") if args.turns else turns_under(args.records)
    if args.limit:
        turns = turns[: args.limit]
    tag = f"{args.policy}__{args.corrupt}__r{args.rep}".replace(":", "-")
    d = os.path.join(args.out, args.run, tag)
    os.makedirs(d, exist_ok=True)
    url = f"http://127.0.0.1:{args.port}/generate"
    n_ok = 0
    t_all = time.time()
    for t in turns:
        conv, turn = t.split("/")
        with safe_open(os.path.join(args.records, conv, turn, "record.safetensors"), framework="np") as f:
            prompt = f.get_tensor("prompt_ids").tolist()
            out_ref = f.get_tensor("output_ids").tolist()
        rid = f"rp::{args.run}::{conv}::{turn}::{args.policy}::{args.corrupt}::{args.rep}"
        body = {
            "input_ids": prompt,
            "sampling_params": {"temperature": 0, "max_new_tokens": len(out_ref), "ignore_eos": True},
            "rid": rid,
        }
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=3600) as r:
            resp = json.loads(r.read())
        dt = time.time() - t0
        out = resp.get("output_ids")
        mi = resp.get("meta_info", {})
        first_diff = next((i for i, (a, b) in enumerate(zip(out or [], out_ref)) if a != b), None)
        exact = out == out_ref
        n_ok += exact
        rec = {
            "conv": conv, "turn": turn, "rid": rid, "prompt_len": len(prompt), "exact": exact,
            "n_out": len(out or []), "first_diff": first_diff, "latency_s": round(dt, 3),
            "completion_tokens": mi.get("completion_tokens"), "spec_verify_ct": mi.get("spec_verify_ct"),
            "spec_accept_length": mi.get("spec_accept_length"), "spec_accept_rate": mi.get("spec_accept_rate"),
            "spec_correct_drafts_histogram": mi.get("spec_correct_drafts_histogram"),
        }
        with open(os.path.join(d, "driver.jsonl"), "a") as fo:
            fo.write(json.dumps(rec) + "\n")
        print(f"{t} exact={exact} first_diff={first_diff} verify_ct={rec['spec_verify_ct']} "
              f"accept_len={rec['spec_accept_length']} {dt:.2f}s", flush=True)
    print(f"{len(turns)} turns, {n_ok} exact, {time.time() - t_all:.1f}s total ({tag})")


if __name__ == "__main__":
    main()
