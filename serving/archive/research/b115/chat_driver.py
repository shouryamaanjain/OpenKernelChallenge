#!/usr/bin/env python3
"""b115 job L chat route: send recorded fresh1 turns through /v1/chat/completions with the record's prompt ids as
"input_ids" (dummy messages), temperature 0, ignore_eos, max_completion_tokens = len(reply), return_token_ids; rid
selects the replay record exactly as for /generate. Run inside okc-real:
    python -I /work/serving/research/b115/chat_driver.py --run R --only t00204/004,t00209/012 [--port 30215]
Writes /nvme/b115/<run>/model__none__r0/chat.jsonl: exact (response token ids == record), usage, finish_reason.
"""
import argparse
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
    ap.add_argument("--only", required=True)
    ap.add_argument("--port", type=int, default=30215)
    args = ap.parse_args()
    d = os.path.join(args.out, args.run, "model__none__r0")
    os.makedirs(d, exist_ok=True)
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    n_ok = 0
    turns = args.only.split(",")
    for t in turns:
        conv, turn = t.split("/")
        with safe_open(os.path.join(args.records, args.set, conv, turn, "record.safetensors"), framework="np") as f:
            prompt = f.get_tensor("prompt_ids").tolist()
            ref = f.get_tensor("output_ids").tolist()
        rid = f"rp::{args.run}::{args.set}/{conv}::{turn}::model::none::0"
        body = {"model": "/nvme/muse", "messages": [{"role": "user", "content": "(input_ids given)"}], "input_ids": prompt,
                "temperature": 0, "max_completion_tokens": len(ref), "ignore_eos": True, "return_token_ids": True,
                "stream": False, "rid": rid}
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                resp = json.loads(r.read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:2000]
            print(f"{t}: HTTP {e.code}: {msg}", flush=True)
            with open(os.path.join(d, "chat.jsonl"), "a") as fo:
                fo.write(json.dumps({"turn": t, "http_error": e.code, "body": msg}) + "\n")
            continue
        ch = resp["choices"][0]
        out = ch.get("response_token_ids") or ch.get("token_ids") or (resp.get("sglext") or {}).get("output_ids")
        exact = out == ref
        n_ok += bool(exact)
        rec = {"turn": t, "exact": exact, "n_out": len(out or []), "first_diff": next((i for i, (a, b) in enumerate(zip(out or [], ref)) if a != b), None),
               "usage": resp.get("usage"), "finish_reason": ch.get("finish_reason"), "latency_s": round(time.time() - t0, 3),
               "has_reasoning_content": bool((ch.get("message") or {}).get("reasoning_content")),
               "choice_keys": sorted(ch.keys())}
        with open(os.path.join(d, "chat.jsonl"), "a") as fo:
            fo.write(json.dumps(rec) + "\n")
        print(f"{t} chat exact={exact} n_out={rec['n_out']} usage={rec['usage']} finish={rec['finish_reason']} "
              f"reasoning_content={rec['has_reasoning_content']}", flush=True)
    print(f"{len(turns)} chat turns, {n_ok} exact ({args.run})", flush=True)


if __name__ == "__main__":
    main()
