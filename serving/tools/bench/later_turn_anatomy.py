#!/usr/bin/env python3
"""Later-turn TTFT through the judge's request path: /generate with input_ids, streaming (rig-only, stdlib).

    python3 later_turn_anatomy.py [--first-tokens 74160] [--turns 6] [--turn-tokens 753] [--max-tokens 220]
One conversation at a time (1 user). Turn 1 sends --first-tokens random ids; every later turn sends the whole
history as ids: the previous prompt, the ids the server generated (so the cached prefix covers them, as with the
judge's replayed conversations) and --turn-tokens new ids. Prints per turn: prompt ids, bytes of the request body,
client time to serialize it, time to first streamed chunk, time to the last one, and the cached-token count the
server reports. With --contexts A,B,... it repeats the conversation at several first-turn lengths: the slope of
later-turn TTFT against context length is the per-context-token cost of a later turn.
"""
import argparse
import http.client
import json
import random
import statistics
import time
import urllib.parse


def turn(conn_args, ids, max_tokens):
    t0 = time.perf_counter()
    body = json.dumps({
        "input_ids": ids,
        "sampling_params": {"max_new_tokens": max_tokens, "temperature": 0, "ignore_eos": True},
        "stream": True,
    }).encode()
    t_ser = time.perf_counter() - t0
    conn = http.client.HTTPConnection(*conn_args, timeout=1800)
    wall0 = time.time()
    t0 = time.perf_counter()
    conn.request("POST", "/generate", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    ttft = None
    out_ids, cached, n_chunks, last_meta = [], None, 0, {}
    for raw in resp:
        line = raw.strip()
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        if ttft is None:
            ttft = time.perf_counter() - t0
        n_chunks += 1
        d = json.loads(payload)
        if "error" in d:
            raise RuntimeError(d["error"])
        if d.get("output_ids"):
            out_ids = d["output_ids"] if len(d["output_ids"]) >= len(out_ids) else out_ids + d["output_ids"]
        meta = d.get("meta_info") or {}
        last_meta = meta or last_meta
        if meta.get("cached_tokens") is not None:
            cached = meta["cached_tokens"]
    total = time.perf_counter() - t0
    conn.close()
    # Server-side stamps (--enable-metrics): absolute ones as ms after the client's send, the rest as given.
    stamps = {}
    for k, v in last_meta.items():
        if isinstance(v, (int, float)) and any(t in k for t in ("_ts", "time", "latency")):
            stamps[k] = (v - wall0) * 1e3 if v > 1e9 else v * 1e3
    return {"ser": t_ser, "bytes": len(body), "ttft": ttft, "total": total, "out_ids": out_ids, "cached": cached,
            "chunks": n_chunks, "stamps": stamps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--contexts", default="74160", help="first-turn lengths in ids, comma separated")
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--turn-tokens", type=int, default=753)
    ap.add_argument("--max-tokens", type=int, default=220)
    ap.add_argument("--vocab", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--gap", type=float, default=0.3, help="client pause between turns, s")
    args = ap.parse_args()
    u = urllib.parse.urlparse(args.url)
    conn_args = (u.hostname, u.port)
    rng = random.Random(args.seed)
    for first in (int(x) for x in args.contexts.split(",")):
        ids = [rng.randrange(1000, args.vocab) for _ in range(first)]
        later = []
        for t in range(args.turns):
            r = turn(conn_args, ids, args.max_tokens)
            print(f"context {first:6d} turn {t}: prompt ids {len(ids):6d} body {r['bytes'] / 1e3:7.1f} KB client json {r['ser'] * 1e3:5.1f} ms | "
                  f"TTFT {r['ttft'] * 1e3:8.1f} ms  total {r['total'] * 1e3:8.1f} ms  chunks {r['chunks']:3d}  out ids {len(r['out_ids']):3d}  "
                  f"cached {r['cached']}", flush=True)
            if r["stamps"]:
                print("    server stamps (ms; absolute ones after the client's send): "
                      + "  ".join(f"{k} {v:.1f}" for k, v in sorted(r["stamps"].items(), key=lambda kv: kv[1])), flush=True)
            if t:
                later.append(r["ttft"])
            ids = ids + r["out_ids"][: args.max_tokens] + [rng.randrange(1000, args.vocab) for _ in range(args.turn_tokens)]
            time.sleep(args.gap)
        if later:
            print(f"context {first:6d}: later-turn TTFT mean {statistics.mean(later) * 1e3:.1f} ms  min {min(later) * 1e3:.1f}  "
                  f"max {max(later) * 1e3:.1f}", flush=True)


if __name__ == "__main__":
    main()
