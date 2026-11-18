#!/usr/bin/env python3
"""Replay multi-turn agentic conversations through the paged real-model server (rig-only).

Run inside the okc-real container (the server binds 127.0.0.1 there), e.g.
    python -I /work/serving/rig/real/driver.py --run oh24k --first 3 --max-turns 20

Each conversation is one public OpenHands trajectory (nebius/SWE-rebench-openhands-trajectories,
/work/serving/rig/traces/openhands/trajectories.parquet). Turn t sends the history to
/v1/chat/completions (temperature 0, max_tokens 220, ignore_eos, the trace's tools as native
OpenAI tools - the Muse chat template renders tools, tool calls and tool results itself), then
appends the model's OWN reply as the assistant message (reasoning + content + any parsed tool
calls) followed by the trace's non-assistant messages that came after the trace's t-th assistant
message (tool results / user messages; tool results keep their tool name). The rid
"rec::<run>::<conv>::<turn>" makes the server-side recorder write
/nvme/records/<run>/<conv>/<turn>/ when RIG_RECORD_DIR is set; the driver writes driver.json
(request summary, usage, timing, reply) next to it.

--ctx-cap N (default 24000): a conversation stops before a turn whose rendered prompt would exceed
N tokens (counted with the checkpoint tokenizer + chat template; the server's usage is logged).
--ctx-cap 0 = uncapped.
"""

CURRENT_DATE = "2026-11-12"  # pinned: the Muse chat template renders the date into the system prompt
import argparse
import copy
import json
import os
import sys
import time
import urllib.request


def load_trajectories(path, indices):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    out, base = {}, 0
    want = sorted(set(indices))
    for g in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        local = [i - base for i in want if base <= i < base + n]
        if local:
            tbl = pf.read_row_group(g, columns=["trajectory_id", "instance_id", "trajectory", "tools"])
            for i in local:
                out[base + i] = tbl.slice(i, 1).to_pylist()[0]
        base += n
        if base > want[-1]:
            break
    return [out[i] for i in indices]


def strip_none(obj):
    """pyarrow structs carry every field of the union schema (None where absent); a tool
    schema like {"enum": None} fails the server's JSON-schema validation."""
    if isinstance(obj, dict):
        return {k: strip_none(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [strip_none(v) for v in obj]
    return obj


def clean_msg(m):
    """Trace message -> chat message the Muse template accepts (no assistant messages here)."""
    role = m["role"]
    msg = {"role": role, "content": m.get("content") or ""}
    if role == "tool":
        msg["name"] = m.get("name") or "tool"
    return msg


def flatten_msg(m):
    if m["role"] == "tool":
        return {"role": "user", "content": f"[tool output: {m.get('name') or 'tool'}]\n{m.get('content') or ''}"}
    return {"role": m["role"], "content": m.get("content") or ""}


def split_turns(traj):
    """-> (initial messages, [non-assistant messages after assistant #t for t = 0..])."""
    first_a = next(i for i, m in enumerate(traj) if m["role"] == "assistant")
    head = traj[:first_a]
    tails, cur = [], None
    for m in traj[first_a:]:
        if m["role"] == "assistant":
            if cur is not None:
                tails.append(cur)
            cur = []
        else:
            cur.append(m)
    if cur is not None:
        tails.append(cur)
    return head, tails


def assistant_from_reply(msg, feedback):
    a = {"role": "assistant", "content": msg.get("content") or ""}
    if feedback == "full" and msg.get("reasoning_content"):
        a["reasoning_content"] = msg["reasoning_content"]
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        try:
            args = json.loads(args) if isinstance(args, str) else args
        except ValueError:
            continue
        if isinstance(args, dict):
            calls.append({"id": tc.get("id") or "call", "type": "function", "function": {"name": fn.get("name"), "arguments": args}})
    if calls:
        a["tool_calls"] = calls
    return a


class Counter:
    def __init__(self, model_dir):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_dir)
        with open(os.path.join(model_dir, "chat_template.jinja")) as f:
            self.template = f.read()

    def count(self, messages, tools):
        text = self.tok.apply_chat_template(
            messages, tools=tools, chat_template=self.template, add_generation_prompt=True, tokenize=False
        )
        return len(self.tok(text, add_special_tokens=False)["input_ids"])


def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--traj", default=None, help="comma-separated trajectory row indices")
    ap.add_argument("--first", type=int, default=1, help="use rows 0..N-1 (ignored with --traj)")
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--ctx-cap", type=int, default=24000, help="0 = uncapped")
    ap.add_argument("--max-tokens", type=int, default=220)
    ap.add_argument("--port", type=int, default=30100)
    ap.add_argument("--feedback", choices=["full", "content"], default="full",
                    help="full: reasoning + content + tool calls of the reply; content: content only (in-tree bench style)")
    ap.add_argument("--tools", choices=["native", "flatten"], default="native")
    ap.add_argument("--records", default="/nvme/records")
    ap.add_argument("--parquet", default="/work/serving/rig/traces/openhands/trajectories.parquet")
    ap.add_argument("--model", default="/nvme/muse")
    ap.add_argument("--timeout", type=float, default=4 * 3600)
    ap.add_argument("--dry-run", action="store_true", help="only render/count the turns")
    ap.add_argument("--resume", action="store_true",
                    help="turns that already have a record (manifest.json + driver.json) reuse the recorded reply")
    args = ap.parse_args()

    idx = [int(x) for x in args.traj.split(",")] if args.traj else list(range(args.first))
    rows = load_trajectories(args.parquet, idx)
    counter = Counter(args.model)
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    summary_path = os.path.join(args.records, args.run, "driver_summary.jsonl")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    t_run = time.time()
    n_turns = 0
    for ti, row in zip(idx, rows):
        conv = f"t{ti:05d}"
        head, tails = split_turns(row["trajectory"])
        tools = strip_none(row["tools"]) if args.tools == "native" else None
        conv_fn = clean_msg if args.tools == "native" else flatten_msg
        messages = [conv_fn(m) for m in head]
        for turn in range(min(args.max_turns, len(tails))):
            n_prompt = counter.count(messages, tools)
            if args.ctx_cap and n_prompt + args.max_tokens > args.ctx_cap:
                print(f"[{conv}] turn {turn}: prompt {n_prompt} tok > cap {args.ctx_cap}; conversation done", flush=True)
                break
            rid = f"rec::{args.run}::{conv}::{turn:03d}"
            body = {
                "model": "default", "messages": messages, "max_tokens": args.max_tokens,
                "temperature": 0, "ignore_eos": True, "chat_template_kwargs": {"current_date": CURRENT_DATE}, "rid": rid,
            }
            if tools:
                body["tools"] = tools
            out_dir = os.path.join(args.records, args.run, conv, f"{turn:03d}")
            done_json = os.path.join(out_dir, "driver.json")
            if args.resume and os.path.exists(done_json) and os.path.exists(os.path.join(out_dir, "manifest.json")):
                with open(done_json) as f:
                    reply = json.load(f)["reply"]
                print(f"[{conv}] turn {turn}: resumed from {done_json}", flush=True)
            elif args.dry_run:
                print(f"[{conv}] turn {turn}: {len(messages)} msgs, ~{n_prompt} prompt tokens (dry run)", flush=True)
                reply = {"content": "(dry run)"}
                resp, dt = None, 0.0
            else:
                t0 = time.time()
                resp = post(url, body, args.timeout)
                dt = time.time() - t0
                reply = resp["choices"][0]["message"]
                u = resp.get("usage", {})
                text = (reply.get("reasoning_content") or "") + "|" + (reply.get("content") or "")
                print(f"[{conv}] turn {turn}: prompt {u.get('prompt_tokens')} (local count {n_prompt}) "
                      f"out {u.get('completion_tokens')} in {dt / 60:.1f} min; reply: {text[:160]!r}", flush=True)
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, "driver.json"), "w") as f:
                    json.dump({"rid": rid, "trajectory_id": row["trajectory_id"], "instance_id": row["instance_id"],
                               "n_messages": len(messages), "local_prompt_tokens": n_prompt, "usage": u,
                               "wall_s": round(dt, 1), "reply": reply, "args": vars(args)}, f, indent=1)
                with open(summary_path, "a") as f:
                    f.write(json.dumps({"conv": conv, "turn": turn, "prompt_tokens": u.get("prompt_tokens"),
                                        "completion_tokens": u.get("completion_tokens"), "wall_s": round(dt, 1)}) + "\n")
                n_turns += 1
            messages = messages + [assistant_from_reply(reply, args.feedback)] + [conv_fn(m) for m in tails[turn]]
    print(f"done: {n_turns} turns in {(time.time() - t_run) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
