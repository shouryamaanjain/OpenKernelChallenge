#!/usr/bin/env python3
"""Hold N concurrent streaming chat completions against a rig server (run inside okc-serve).

    python3 hold_load.py N [--max-tokens 600] [--prompt-tokens 200] [--port 30000]
Prints, per request, completion tokens and decode speed after the first token, then totals.
Used to keep a steady decode batch of N requests while a profiler captures a window.
"""
import argparse
import http.client
import json
import threading
import time


def one(i, args, out):
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": f"request {i}: " + "alpha beta gamma delta " * (args.prompt_tokens // 4)}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=1800)
    t0 = time.time()
    conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    first = last = None
    usage = None
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        d = json.loads(line[5:])
        if d.get("usage"):
            usage = d["usage"]
        if d.get("choices"):
            now = time.time()
            first = first or now
            last = now
    out[i] = (t0, first, last, usage)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--prompt-tokens", type=int, default=200)
    ap.add_argument("--port", type=int, default=30000)
    args = ap.parse_args()
    out = {}
    th = [threading.Thread(target=one, args=(i, args, out)) for i in range(args.n)]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join()
    wall = time.time() - t0
    tot = 0
    speeds = []
    for i in sorted(out):
        s, first, last, usage = out[i]
        ct = (usage or {}).get("completion_tokens", 0)
        tot += ct
        if first and last and last > first:
            speeds.append((ct - 1) / (last - first))
    speeds.sort()
    med = speeds[len(speeds) // 2] if speeds else 0
    print(f"n={args.n} wall={wall:.2f}s completion_tokens={tot} total_tok/s={tot / wall:.1f} "
          f"per-request decode tok/s median={med:.1f} min={speeds[0] if speeds else 0:.1f}")


if __name__ == "__main__":
    main()
