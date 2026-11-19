#!/usr/bin/env python3
"""b115 driver: replay one stretch per prompt-only record (teacher forcing) through the b115 replay server.
Run inside okc-real:
    python -I /work/serving/research/b115/driver.py --run R --policy dense|model|dp:1 [--L 1600] [--conc 4]
           [--only gen1/book_de,place1/t00010] [--limit N] [--port 30215]
Stretch per record: S = 4096 + floor(u * (P0 - 4096 - L - 8)), u from sha1(record name) (deterministic);
prompt = prompt_ids[:S], 'reply' = prompt_ids[S:S+L]; rid rp::<run>::<recrun/conv>::000@S+L::<policy>::none::0.
Checks the generated ids equal prompt_ids[S:S+L]; one line per stretch to /nvme/b115/<run>/<tag>/driver.jsonl.
"""
import argparse
import concurrent.futures as cf
import glob
import hashlib
import json
import os
import time
import urllib.request

from safetensors import safe_open


def records(root):
    return sorted(os.path.relpath(os.path.dirname(os.path.dirname(p)), root)
                  for p in glob.glob(os.path.join(root, "*", "*", "000", "record.safetensors")))


def pick_S(name, P0, L, lo=4096):
    u = int(hashlib.sha1(name.encode()).hexdigest()[:8], 16) / 2**32
    return lo + int(u * (P0 - lo - L - 8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="/nvme/records")
    ap.add_argument("--out", default="/nvme/b115")
    ap.add_argument("--run", required=True)
    ap.add_argument("--policy", default="dense")
    ap.add_argument("--L", type=int, default=1600)
    ap.add_argument("--S-shift", type=int, default=0, help="add to S (second stretch)")
    ap.add_argument("--conc", type=int, default=4)
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--port", type=int, default=30215)
    ap.add_argument("--ctx-keep", type=int, default=0, help="rows kept before S (0 = server default B115_CTX_KEEP)")
    args = ap.parse_args()
    recs = args.only.split(",") if args.only else records(args.records)
    if args.limit:
        recs = recs[: args.limit]
    tag = f"{args.policy}__none__r0".replace(":", "-")
    d = os.path.join(args.out, args.run, tag)
    os.makedirs(d, exist_ok=True)
    url = f"http://127.0.0.1:{args.port}/generate"

    def one(rec):
        with safe_open(os.path.join(args.records, rec, "000", "record.safetensors"), framework="np") as f:
            ids = f.get_tensor("prompt_ids").tolist()
        P0 = len(ids)
        L = args.L
        S = pick_S(rec, P0, L) + args.S_shift
        assert 4096 <= S and S + L + 8 <= P0, (rec, S, L, P0)
        keep = f"~{args.ctx_keep}" if args.ctx_keep else ""
        rid = f"rp::{args.run}::{rec}::000@{S}+{L}{keep}::{args.policy}::none::0"
        body = {"input_ids": ids[:S],
                "sampling_params": {"temperature": 0, "max_new_tokens": L, "ignore_eos": True},
                "rid": rid}
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=3600) as r:
            resp = json.loads(r.read())
        dt = time.time() - t0
        out = resp.get("output_ids") or []
        ref = ids[S:S + L]
        first_diff = next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b), None)
        mi = resp.get("meta_info", {})
        rec_out = {"rec": rec, "S": S, "L": L, "P0": P0, "rid": rid, "exact": out == ref, "n_out": len(out),
                   "first_diff": first_diff, "latency_s": round(dt, 3), "spec_verify_ct": mi.get("spec_verify_ct"),
                   "spec_accept_length": mi.get("spec_accept_length")}
        return rec_out

    t_all = time.time()
    n_ok = 0
    with cf.ThreadPoolExecutor(args.conc) as ex, open(os.path.join(d, "driver.jsonl"), "a") as fo:
        for r in ex.map(one, recs):
            n_ok += r["exact"]
            fo.write(json.dumps(r) + "\n")
            fo.flush()
            print(f"{r['rec']} S={r['S']} exact={r['exact']} first_diff={r['first_diff']} verify_ct={r['spec_verify_ct']} "
                  f"accept_len={r['spec_accept_length']} {r['latency_s']:.1f}s", flush=True)
    print(f"{len(recs)} stretches, {n_ok} exact, {time.time() - t_all:.1f}s total ({args.run}/{tag})", flush=True)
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
    raise SystemExit(0 if n_ok == len(recs) and bad == 0 else 1)


if __name__ == "__main__":
    main()
