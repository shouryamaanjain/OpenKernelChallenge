#!/usr/bin/env python3
"""b117: fresh greedy recordings of the real Muse model at 16-24K-token agentic prompts (rig-only).

Run inside okc-real (server on 127.0.0.1:30100 started with RECORD_DIR=/nvme/records):
    python -I /work/serving/research/b117/driver_b117.py --run fresh1 --traj 120,250 --turns 3 --deadline <unix>
    python -I /work/serving/research/b117/driver_b117.py --plan --traj 100-160      (CPU only: pick rows)

Same conversation construction as rig/real/driver.py (night1): public OpenHands trajectories, native tools,
temperature 0, max_tokens 220, ignore_eos, current_date pinned, the model's OWN reply (reasoning + content +
tool calls) fed back before the trace's next tool results. Difference: to reach 16-24K-token prompts without
recording ~10 short turns first, the history BEFORE the first recorded turn uses the trace's own assistant
messages (Qwen3-Coder replies with their tool calls); the first recorded turn is the first trace turn whose
rendered prompt is >= --start-tokens, and --turns consecutive turns are recorded from there (model's own
replies from then on). Turn directories keep the trace's turn index (e.g. t00123/017).

--deadline UNIX: do not start a turn unless now + --turn-est seconds <= deadline (exit code 3 if stopped early).
Every completed turn appends one line to /work/serving/rig/logs/chain-pl.status (prefix b117-rec).
--resume: turns with manifest.json + driver.json reuse the recorded reply (rebuilds the history).
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, "/work/serving/rig/real")
import driver as base  # noqa: E402  (rig/real/driver.py: load_trajectories, strip_none, clean_msg, Counter, post, ...)

STATUS = "/work/serving/rig/logs/chain-pl.status"


def parse_rows(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def trace_assistant(m):
    a = {"role": "assistant", "content": m.get("content") or ""}
    calls = []
    for tc in m.get("tool_calls") or []:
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


def split_all(traj):
    """-> head, [assistant #t], [non-assistant messages after assistant #t]."""
    first_a = next(i for i, m in enumerate(traj) if m["role"] == "assistant")
    head, asst, tails, cur = traj[:first_a], [], [], None
    for m in traj[first_a:]:
        if m["role"] == "assistant":
            if cur is not None:
                tails.append(cur)
            asst.append(m)
            cur = []
        else:
            cur.append(m)
    if cur is not None:
        tails.append(cur)
    return head, asst, tails


def status(line):
    try:
        with open(STATUS, "a") as f:
            f.write(f"b117-rec {line} {time.strftime('%H:%M:%S', time.gmtime())}\n")
    except OSError as e:
        print(f"status write failed: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="fresh1")
    ap.add_argument("--traj", required=True, help="rows, e.g. 120,250 or 100-160")
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--start-tokens", type=int, default=16000)
    ap.add_argument("--ctx-cap", type=int, default=24000, help="a turn whose prompt + max_tokens exceeds this is not run")
    ap.add_argument("--max-tokens", type=int, default=220)
    ap.add_argument("--port", type=int, default=30100)
    ap.add_argument("--records", default="/nvme/records")
    ap.add_argument("--parquet", default="/work/serving/rig/traces/openhands/trajectories.parquet")
    ap.add_argument("--model", default="/nvme/muse")
    ap.add_argument("--timeout", type=float, default=3 * 3600)
    ap.add_argument("--deadline", type=float, default=0)
    ap.add_argument("--turn-est", type=float, default=450)
    ap.add_argument("--plan", action="store_true", help="only print, per row, the start turn and trace-estimated lengths")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    idx = parse_rows(args.traj)
    rows = base.load_trajectories(args.parquet, idx)
    counter = base.Counter(args.model)
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    summary_path = os.path.join(args.records, args.run, "driver_summary.jsonl")
    if not args.plan:
        os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    t_run, n_turns, stopped = time.time(), 0, False
    for ti, row in zip(idx, rows):
        if stopped:
            break
        conv = f"t{ti:05d}"
        head, asst, tails = split_all(row["trajectory"])
        tools = base.strip_none(row["tools"])
        messages = [base.clean_msg(m) for m in head]
        # Trace history until the prompt reaches --start-tokens.
        t, n_prompt = 0, counter.count(messages, tools)
        while t < len(tails) and n_prompt < args.start_tokens:
            messages = messages + [trace_assistant(asst[t])] + [base.clean_msg(m) for m in tails[t]]
            t += 1
            n_prompt = counter.count(messages, tools)
        if t >= len(tails) or n_prompt + args.max_tokens > args.ctx_cap:
            print(f"[{conv}] {row['instance_id']}: no start turn (t={t}/{len(tails)}, prompt {n_prompt}); skipped", flush=True)
            continue
        if args.plan:
            est, m2 = [n_prompt], messages
            for k in range(t, min(t + args.turns - 1, len(tails) - 1)):
                m2 = m2 + [trace_assistant(asst[k])] + [base.clean_msg(m) for m in tails[k]]
                est.append(counter.count(m2, tools))
            print(json.dumps({"row": ti, "conv": conv, "instance": row["instance_id"], "repo": row.get("repo"),
                              "n_turns": len(tails), "start_turn": t, "est_prompts": est}), flush=True)
            continue
        for turn in range(t, min(t + args.turns, len(tails))):
            n_prompt = counter.count(messages, tools)
            if n_prompt + args.max_tokens > args.ctx_cap:
                print(f"[{conv}] turn {turn}: prompt {n_prompt} > cap {args.ctx_cap}; conversation done", flush=True)
                break
            rid = f"rec::{args.run}::{conv}::{turn:03d}"
            out_dir = os.path.join(args.records, args.run, conv, f"{turn:03d}")
            done_json = os.path.join(out_dir, "driver.json")
            if args.resume and os.path.exists(done_json) and os.path.exists(os.path.join(out_dir, "manifest.json")):
                with open(done_json) as f:
                    reply = json.load(f)["reply"]
                print(f"[{conv}] turn {turn}: resumed from {done_json}", flush=True)
            else:
                if args.deadline and time.time() + args.turn_est > args.deadline:
                    print(f"[{conv}] turn {turn}: deadline reached, stopping", flush=True)
                    stopped = True
                    break
                body = {"model": "default", "messages": messages, "max_tokens": args.max_tokens, "temperature": 0,
                        "ignore_eos": True, "chat_template_kwargs": {"current_date": base.CURRENT_DATE}, "rid": rid,
                        "tools": tools}
                t0 = time.time()
                resp = base.post(url, body, args.timeout)
                dt = time.time() - t0
                reply = resp["choices"][0]["message"]
                u = resp.get("usage", {})
                text = (reply.get("reasoning_content") or "") + "|" + (reply.get("content") or "")
                print(f"[{conv}] turn {turn}: prompt {u.get('prompt_tokens')} (local count {n_prompt}) "
                      f"out {u.get('completion_tokens')} in {dt / 60:.1f} min; reply: {text[:160]!r}", flush=True)
                os.makedirs(out_dir, exist_ok=True)
                with open(done_json, "w") as f:
                    json.dump({"rid": rid, "trajectory_id": row["trajectory_id"], "instance_id": row["instance_id"],
                               "n_messages": len(messages), "local_prompt_tokens": n_prompt, "usage": u,
                               "wall_s": round(dt, 1), "reply": reply, "history": "trace assistant messages before "
                               f"turn {t}, model's own replies from turn {t}", "first_recorded_turn": t,
                               "args": vars(args)}, f, indent=1)
                with open(summary_path, "a") as f:
                    f.write(json.dumps({"conv": conv, "turn": turn, "prompt_tokens": u.get("prompt_tokens"),
                                        "completion_tokens": u.get("completion_tokens"), "wall_s": round(dt, 1),
                                        "first_recorded_turn": t}) + "\n")
                n_turns += 1
                total = sum(1 for _ in open(summary_path))
                status(f"{args.run} {conv}/{turn:03d} prompt {u.get('prompt_tokens')} out {u.get('completion_tokens')} "
                       f"{dt:.0f}s; {total} turns recorded in /opt/dlami/nvme/okc/records/{args.run}")
            messages = messages + [base.assistant_from_reply(reply, "full")] + [base.clean_msg(m) for m in tails[turn]]
    print(f"done: {n_turns} turns in {(time.time() - t_run) / 60:.1f} min{' (deadline)' if stopped else ''}", flush=True)
    sys.exit(3 if stopped else 0)


if __name__ == "__main__":
    main()
