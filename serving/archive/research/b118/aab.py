#!/usr/bin/env python3
"""b118 A/A/B on ONE paged-real server with a SHARED prompt KV (radix cache on): the same fresh1 prompt is decoded
several times in a row; a request is either
  W / A  lookup vetoed: a stop string that can never match makes `_lookup_plain` false (walk proposals only), or
  B      lookup active (plain request).
W is the first run (it prefills the prompt and fills the cache); every later run reuses the cached prompt KV, so
the paged rig's prefill noise (stock Marlin is not run-to-run reproducible on large batches) is the SAME for all
of them. Then A == A is the determinism check of decode, and any A v B difference is caused by the proposals alone.

    python -I /work/serving/research/b118/aab.py --turns t00204/004 --seq W,A,B,A,B --out /work/serving/research/b118/aab

One JSON line per run in <out>/runs.jsonl (output ids, per-token logprobs + top-3, verify steps, cached tokens).
"""
import argparse
import json
import os
import sys
import time
import urllib.request

from safetensors import safe_open

NEVER = "b118-never-matches"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", required=True)
    ap.add_argument("--seq", default="W,A,B,A,B")
    ap.add_argument("--records", default="/nvme/records/fresh1")
    ap.add_argument("--out", default="/work/serving/research/b118/aab")
    ap.add_argument("--port", type=int, default=30130)
    ap.add_argument("--deadline", type=float, default=0)
    ap.add_argument("--run-est", type=float, default=420)
    ap.add_argument("--max-new", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "runs.jsonl")
    url = f"http://127.0.0.1:{args.port}/generate"
    for t in [x for x in args.turns.split(",") if x]:
        conv, turn = t.split("/")
        with safe_open(os.path.join(args.records, conv, turn, "record.safetensors"), framework="np") as f:
            prompt = f.get_tensor("prompt_ids").tolist()
            ref = f.get_tensor("output_ids").tolist()
        n_new = args.max_new or len(ref)
        outs = []
        for k, mode in enumerate([x for x in args.seq.split(",") if x]):
            if args.deadline and time.time() + args.run_est > args.deadline:
                print(f"{t} run {k} {mode}: deadline reached, stopping", flush=True)
                sys.exit(3)
            sp = {"temperature": 0, "max_new_tokens": n_new, "ignore_eos": True}
            if mode in ("W", "A"):
                sp["stop"] = [NEVER]
            body = {"input_ids": prompt, "sampling_params": sp, "return_logprob": True, "top_logprobs_num": 3,
                    "rid": f"b118aab::{mode}{k}::{conv}::{turn}::{int(time.time())}"}
            req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=4 * 3600) as r:
                resp = json.loads(r.read())
            dt = time.time() - t0
            out = resp.get("output_ids") or []
            mi = resp.get("meta_info", {})
            rec = {"turn": t, "k": k, "mode": mode, "t_start": round(t0, 3), "wall_s": round(dt, 1),
                   "prompt_len": len(prompt), "prompt_tokens": mi.get("prompt_tokens"),
                   "cached_tokens": mi.get("cached_tokens"), "n_out": len(out),
                   "spec_verify_ct": mi.get("spec_verify_ct"),
                   "hist": mi.get("spec_correct_drafts_histogram"), "finish": mi.get("finish_reason"),
                   "first_diff_vs_fresh1": next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b), None),
                   "output_ids": out, "output_token_logprobs": mi.get("output_token_logprobs"),
                   "output_top_logprobs": mi.get("output_top_logprobs")}
            with open(path, "a") as fo:
                fo.write(json.dumps(rec) + "\n")
            outs.append((mode, k, out, rec))
            line = (f"{t} run {k} {mode}: {dt:.0f}s cached {rec['cached_tokens']}/{rec['prompt_tokens']} steps "
                    f"{rec['spec_verify_ct']} hist {rec['hist']} first_diff_vs_fresh1 {rec['first_diff_vs_fresh1']}")
            for m2, k2, o2, r2 in outs[:-1]:
                d = next((i for i, (a, b) in enumerate(zip(out, o2)) if a != b), None)
                extra = ""
                if d is not None and rec["output_top_logprobs"] and r2["output_top_logprobs"]:
                    ta, tb = rec["output_top_logprobs"][d], r2["output_top_logprobs"][d]
                    extra = (f" (this run top3 {[(round(x[0], 3), x[1]) for x in ta]}; run {k2} top3 "
                             f"{[(round(x[0], 3), x[1]) for x in tb]})")
                line += f" | v run {k2} {m2}: first diff {d}{extra}"
            print(line, flush=True)


if __name__ == "__main__":
    main()
