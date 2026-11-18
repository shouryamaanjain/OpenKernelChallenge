#!/usr/bin/env python3
"""Send several recorded turns to the replay server at the same time (rig-only). Run inside okc-real:
    python -I /work/serving/rig/replay/driver_conc.py --run R --policy model --rep c4 --turns t00001/015,t00002/011,...
Each turn's exact recorded prompt ids go to /generate together (one thread per turn, temperature 0,
220 tokens, ignore_eos); outputs are checked against the recorded output_ids and one line per turn is
appended to /nvme/replay/<run>/<policy>__<corrupt>__r<rep>/driver.jsonl (same format as driver.py).
"""
import argparse
import json
import os
import threading
import time
import urllib.request

from safetensors import safe_open


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="/nvme/records/night1")
    ap.add_argument("--out", default="/nvme/replay")
    ap.add_argument("--run", required=True)
    ap.add_argument("--policy", default="model")
    ap.add_argument("--corrupt", default="none")
    ap.add_argument("--rep", required=True)
    ap.add_argument("--turns", required=True)
    ap.add_argument("--port", type=int, default=30210)
    args = ap.parse_args()
    tag = f"{args.policy}__{args.corrupt}__r{args.rep}".replace(":", "-")
    d = os.path.join(args.out, args.run, tag)
    os.makedirs(d, exist_ok=True)
    url = f"http://127.0.0.1:{args.port}/generate"
    results = {}
    barrier = threading.Barrier(len(args.turns.split(",")))

    def run(t):
        conv, turn = t.split("/")
        with safe_open(os.path.join(args.records, conv, turn, "record.safetensors"), framework="np") as f:
            prompt = f.get_tensor("prompt_ids").tolist()
            out_ref = f.get_tensor("output_ids").tolist()
        rid = f"rp::{args.run}::{conv}::{turn}::{args.policy}::{args.corrupt}::{args.rep}"
        body = {"input_ids": prompt, "rid": rid,
                "sampling_params": {"temperature": 0, "max_new_tokens": len(out_ref), "ignore_eos": True}}
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        barrier.wait()
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=3600) as r:
            resp = json.loads(r.read())
        out, mi = resp.get("output_ids"), resp.get("meta_info", {})
        results[t] = {
            "conv": conv, "turn": turn, "rid": rid, "prompt_len": len(prompt), "exact": out == out_ref,
            "n_out": len(out or []), "first_diff": next((i for i, (a, b) in enumerate(zip(out or [], out_ref)) if a != b), None),
            "latency_s": round(time.time() - t0, 3), "completion_tokens": mi.get("completion_tokens"),
            "spec_verify_ct": mi.get("spec_verify_ct"), "spec_accept_length": mi.get("spec_accept_length"),
        }

    threads = [threading.Thread(target=run, args=(t,)) for t in args.turns.split(",")]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    with open(os.path.join(d, "driver.jsonl"), "a") as fo:
        for t in args.turns.split(","):
            fo.write(json.dumps(results[t]) + "\n")
            r = results[t]
            print(f"{t} prompt {r['prompt_len']} exact={r['exact']} first_diff={r['first_diff']} verify_ct={r['spec_verify_ct']} {r['latency_s']}s")
    print(f"{len(results)} concurrent turns, {sum(r['exact'] for r in results.values())} exact ({tag})")


if __name__ == "__main__":
    main()
