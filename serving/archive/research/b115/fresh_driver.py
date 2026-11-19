#!/usr/bin/env python3
"""b115 job F driver: replay recorded GREEDY turns (prompt + the model's own 220-token reply, taps for the last
4,096 prompt rows and every generated row) through the b115 replay server. Run inside okc-real:
    python -I /work/serving/research/b115/fresh_driver.py --run R --policy dense|model [--records /nvme/records]
           [--set fresh1] [--conc 4] [--port 30215]
rid rp::<run>::<set>/<conv>::<turn>::<policy>::none::0 (the unsliced Turn path of research/b115/replay.py: rows
before the 4,096-row tail are zeros, outside the drafter's 2,048 window). Checks the generated ids equal the
recorded output_ids. dense = anchor at every output position 0..218 (forced rejection), lattice dumped per anchor.
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import time
import urllib.request

from safetensors import safe_open


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="/nvme/records")
    ap.add_argument("--set", default="fresh1")
    ap.add_argument("--out", default="/nvme/b115")
    ap.add_argument("--run", required=True)
    ap.add_argument("--policy", default="dense")
    ap.add_argument("--conc", type=int, default=4)
    ap.add_argument("--only", default="")
    ap.add_argument("--port", type=int, default=30215)
    ap.add_argument("--logit-bias", default="", help='JSON dict for sampling_params.logit_bias, e.g. {"5": 0.0}')
    ap.add_argument("--stop", default="", help='JSON list for sampling_params.stop, e.g. ["zzzz-never-occurs"]')
    args = ap.parse_args()
    root = os.path.join(args.records, args.set)
    turns = sorted(os.path.relpath(os.path.dirname(p), root)
                   for p in glob.glob(os.path.join(root, "*", "*", "manifest.json")))
    if args.only:
        turns = [t for t in turns if t in args.only.split(",")]
    tag = f"{args.policy}__none__r0".replace(":", "-")
    d = os.path.join(args.out, args.run, tag)
    os.makedirs(d, exist_ok=True)
    url = f"http://127.0.0.1:{args.port}/generate"

    def one(t):
        conv, turn = t.split("/")
        with safe_open(os.path.join(root, conv, turn, "record.safetensors"), framework="np") as f:
            prompt = f.get_tensor("prompt_ids").tolist()
            ref = f.get_tensor("output_ids").tolist()
        rid = f"rp::{args.run}::{args.set}/{conv}::{turn}::{args.policy}::none::0"
        sp = {"temperature": 0, "max_new_tokens": len(ref), "ignore_eos": True}
        if args.logit_bias:
            sp["logit_bias"] = json.loads(args.logit_bias)
        if args.stop:
            sp["stop"] = json.loads(args.stop)
        body = {"input_ids": prompt, "sampling_params": sp, "rid": rid}
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=3600) as r:
            resp = json.loads(r.read())
        out = resp.get("output_ids") or []
        mi = resp.get("meta_info", {})
        first_diff = next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b), None)
        return {"turn": t, "prompt_len": len(prompt), "exact": out == ref, "n_out": len(out), "first_diff": first_diff,
                "latency_s": round(time.time() - t0, 3), "spec_verify_ct": mi.get("spec_verify_ct"),
                "spec_accept_length": mi.get("spec_accept_length")}

    n_ok = 0
    t_all = time.time()
    with cf.ThreadPoolExecutor(args.conc) as ex, open(os.path.join(d, "driver.jsonl"), "a") as fo:
        for r in ex.map(one, turns):
            n_ok += r["exact"]
            fo.write(json.dumps(r) + "\n")
            print(f"{r['turn']} P={r['prompt_len']} exact={r['exact']} first_diff={r['first_diff']} "
                  f"verify_ct={r['spec_verify_ct']} accept_len={r['spec_accept_length']} {r['latency_s']:.1f}s", flush=True)
    print(f"{len(turns)} turns, {n_ok} exact, {time.time() - t_all:.1f}s total ({args.run}/{tag})", flush=True)
    bad = 0
    tj = os.path.join(d, "turns.jsonl")
    if os.path.exists(tj):
        for l in open(tj):
            e = json.loads(l)
            if e.get("errors") or e.get("lat_mismatch") or e.get("lat_missing"):
                bad += 1
                print(f"  {e['conv']} {e['turn']}: errors {e['errors'][:3]} lat_mismatch {e.get('lat_mismatch')} "
                      f"lat_missing {e.get('lat_missing')} of {e.get('lat_steps')}", flush=True)
    print(f"turns with errors / lattice mismatches: {bad}", flush=True)
    raise SystemExit(0 if n_ok == len(turns) and bad == 0 else 1)


if __name__ == "__main__":
    main()
