#!/usr/bin/env python3
"""Record expert routing of whole long prompts on the paged real-model server (rig-only).

Run inside okc-real against a server started with RECORD_DIR set and EXTRA_ENV="RIG_RECORD_TAIL=200000"
(the recorder then keeps routing for every prompt token, not only the last 4096):
    python -I /work/serving/rig/real/routes_long.py --run place1 --traj 20-40 --tokens 74000 [--dry-run]

One request per public OpenHands trajectory (rig/traces/openhands/trajectories.parquet): the trace's own
history (system, user, the trace's assistant messages with their tool calls, tool results) cut at the last
message that keeps the rendered prompt within --tokens, sent as one chat request with max_tokens 1. That is
the shape of a first turn of a long agentic conversation. Trajectories shorter than --min-tokens are skipped.
rid rec::<run>::t<row>::000 -> /nvme/records/<run>/t<row>/000/record.safetensors (prompt_tail_experts).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import driver as D  # noqa: E402


def to_chat(m):
    if m["role"] == "assistant":
        return D.assistant_from_reply(m, "content")
    return D.clean_msg(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--traj", required=True, help="rows: A-B and/or comma-separated")
    ap.add_argument("--tokens", type=int, default=74000)
    ap.add_argument("--min-tokens", type=int, default=40000)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many recorded prompts")
    ap.add_argument("--port", type=int, default=30100)
    ap.add_argument("--records", default="/nvme/records")
    ap.add_argument("--parquet", default="/work/serving/rig/traces/openhands/trajectories.parquet")
    ap.add_argument("--model", default="/nvme/muse")
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    idx = []
    for part in args.traj.split(","):
        if "-" in part:
            a, b = part.split("-")
            idx.extend(range(int(a), int(b) + 1))
        else:
            idx.append(int(part))
    counter = D.Counter(args.model)
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    done = 0
    for ti in idx:
        row = D.load_trajectories(args.parquet, [ti])[0]
        tools = D.strip_none(row["tools"])
        msgs = [to_chat(D.strip_none(m)) for m in row["trajectory"]]
        total = counter.count(msgs, tools)
        if total < args.min_tokens:
            print(f"[t{ti:05d}] {len(msgs)} msgs, {total} tokens: too short, skipped", flush=True)
            continue
        lo, hi = 1, len(msgs)  # largest k with count(msgs[:k]) <= --tokens
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if counter.count(msgs[:mid], tools) <= args.tokens:
                lo = mid
            else:
                hi = mid - 1
        k = lo
        while k > 1 and msgs[k - 1]["role"] == "assistant":
            k -= 1
        n_prompt = counter.count(msgs[:k], tools)
        conv = f"t{ti:05d}"
        out_dir = os.path.join(args.records, args.run, conv, "000")
        if os.path.exists(os.path.join(out_dir, "manifest.json")):
            print(f"[{conv}] already recorded", flush=True)
            done += 1
            continue
        print(f"[{conv}] {k}/{len(msgs)} msgs, {n_prompt} of {total} tokens" + (" (dry run)" if args.dry_run else ""), flush=True)
        if not args.dry_run:
            body = {
                "model": "default", "messages": msgs[:k], "tools": tools, "max_tokens": 1, "temperature": 0, "ignore_eos": True,
                "chat_template_kwargs": {"current_date": D.CURRENT_DATE}, "rid": f"rec::{args.run}::{conv}::000",
            }
            t0 = time.time()
            resp = D.post(url, body, args.timeout)
            u = resp.get("usage", {})
            print(f"[{conv}] prompt {u.get('prompt_tokens')} in {(time.time() - t0) / 60:.1f} min", flush=True)
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "driver.json"), "w") as f:
                json.dump({"row": ti, "trajectory_id": row["trajectory_id"], "messages": k, "prompt_tokens": u.get("prompt_tokens")}, f)
        done += 1
        if args.limit and done >= args.limit:
            break


if __name__ == "__main__":
    main()
