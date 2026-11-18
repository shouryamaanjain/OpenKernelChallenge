#!/usr/bin/env python3
"""Synthetic multi-turn "agentic" load against an SGLang server (stdlib only).

N concurrent conversations. Turn 1 is a long prompt (system + user, --first-tokens), every
later turn appends the assistant's previous reply plus ~--turn-tokens of new user content.
Each turn requests --max-tokens tokens with ignore_eos (random weights would otherwise stop
at an arbitrary EOS) through /v1/chat/completions with streaming.

Per request it records TTFT, decode speed (tokens after the first / time after the first),
completion tokens and cached prompt tokens (usage.prompt_tokens_details.cached_tokens, needs
--enable-cache-report on the server). It prints one line per request and a summary.

  python3 agentic_load.py --url http://127.0.0.1:30000 --conversations 4 --turns 4 \
      --first-tokens 8000-60000 --turn-tokens 1000 --max-tokens 220 --json out.json

Prompt lengths are calibrated with the target tokenizer when `tokenizers` is importable and
--tokenizer points at a tokenizer.json (inside okc-serve), else with ~3.6 chars per token.
"""

import argparse
import http.client
import json
import random
import statistics
import sys
import threading
import time
import urllib.parse

WORDS = (
    "the a of to and in is that for it with as on be this by are from at or an was not "
    "function return value error test build config server request response cache token "
    "model layer kernel batch thread queue buffer memory index offset handle module patch "
    "file path line commit branch merge review issue fix update refactor parse schema field"
).split()
IDENTS = (
    "foo bar baz qux item node edge graph tree leaf root parent child left right head tail "
    "count total size length width height offset stride scale bias weight grad loss step "
    "req resp ctx cfg args opts state cache pool slot page block chunk span seq pos idx"
).split()


def _ident(rng):
    return "_".join(rng.choice(IDENTS) for _ in range(rng.randint(1, 3)))


def _code_block(rng):
    fn = _ident(rng)
    args = ", ".join(_ident(rng) for _ in range(rng.randint(1, 4)))
    lines = [f"def {fn}({args}):", f'    """{" ".join(rng.choice(WORDS) for _ in range(rng.randint(5, 14)))}."""']
    for _ in range(rng.randint(3, 14)):
        kind = rng.random()
        a, b = _ident(rng), _ident(rng)
        if kind < 0.3:
            lines.append(f"    {a} = {b}[{rng.randint(0, 64)}] + {rng.random():.4f} * {_ident(rng)}")
        elif kind < 0.5:
            lines.append(f"    if {a} is None or len({b}) > {rng.randint(1, 4096)}:")
            lines.append(f"        raise ValueError(f\"bad {a}: {{{b}!r}}\")")
        elif kind < 0.7:
            lines.append(f"    for {a} in range({rng.randint(1, 512)}):")
            lines.append(f"        {b}.append({_ident(rng)}({a}, {rng.randint(0, 9)}))")
        else:
            lines.append(f"    # {' '.join(rng.choice(WORDS) for _ in range(rng.randint(4, 12)))}")
    lines.append(f"    return {_ident(rng)}")
    return "\n".join(lines)


def _prose(rng):
    sents = []
    for _ in range(rng.randint(2, 6)):
        w = [rng.choice(WORDS + IDENTS) for _ in range(rng.randint(6, 22))]
        w[0] = w[0].capitalize()
        sents.append(" ".join(w) + rng.choice([".", ".", ".", "?", ":"]))
    return " ".join(sents)


def _tool_output(rng):
    rows = [f"{_ident(rng)}/{_ident(rng)}.py:{rng.randint(1, 3000)}: {_prose(rng)[:80]}" for _ in range(rng.randint(3, 12))]
    return "```\n$ grep -rn " + _ident(rng) + " .\n" + "\n".join(rows) + "\n```"


class Sizer:
    def __init__(self, tokenizer_path):
        self.tok = None
        if tokenizer_path:
            try:
                from tokenizers import Tokenizer

                self.tok = Tokenizer.from_file(tokenizer_path)
            except Exception as e:  # noqa: BLE001
                print(f"[load] tokenizer unavailable ({e}); estimating 3.6 chars/token", file=sys.stderr)

    def count(self, text):
        if self.tok is not None:
            return len(self.tok.encode(text, add_special_tokens=False).ids)
        return int(len(text) / 3.6)


def make_text(rng, sizer, target_tokens):
    parts, n = [], 0
    while n < target_tokens:
        r = rng.random()
        piece = _code_block(rng) if r < 0.45 else (_tool_output(rng) if r < 0.65 else _prose(rng))
        c = sizer.count(piece) + 1
        parts.append(piece)
        n += c
    return "\n\n".join(parts)


def parse_range(s):
    if "-" in s:
        lo, hi = s.split("-")
        return int(lo), int(hi)
    return int(s), int(s)


class Result:
    __slots__ = ("conv", "turn", "prompt_tokens", "cached_tokens", "completion_tokens", "ttft", "decode_tps", "e2e", "chunks", "error", "t_start", "t_end")

    def __init__(self, conv, turn):
        self.conv, self.turn = conv, turn
        self.prompt_tokens = self.cached_tokens = self.completion_tokens = None
        self.ttft = self.decode_tps = self.e2e = None
        self.chunks = 0
        self.error = None
        self.t_start = self.t_end = None


_TEMPLATE_TOKENIZER = None


def render_prompt(tokenizer_dir, messages):
    """Client-side chat template (needs transformers, i.e. inside okc-serve): the text a completions client sends."""
    global _TEMPLATE_TOKENIZER
    if _TEMPLATE_TOKENIZER is None:
        from transformers import AutoTokenizer

        _TEMPLATE_TOKENIZER = AutoTokenizer.from_pretrained(tokenizer_dir)
    return _TEMPLATE_TOKENIZER.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def stream_chat(url, payload, timeout, path="/v1/chat/completions"):
    """POST a streaming chat or completions request; returns (text, usage, t_first, t_last, chunks)."""
    u = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    body = json.dumps(payload).encode()
    conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {resp.read()[:500]!r}")
    text, usage, t_first, t_last, chunks = [], None, None, None, 0
    for raw in resp:
        line = raw.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        ev = json.loads(data)
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            piece = (d.get("content") or "") + (d.get("reasoning_content") or "") + (ch.get("text") or "")
            if piece:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                t_last = now
                chunks += 1
                text.append(piece)
    conn.close()
    return "".join(text), usage, t_first, t_last, chunks


def run_conversation(ci, args, sizer, results, lock, t0):
    rng = random.Random(args.seed * 1000 + ci)
    lo, hi = parse_range(args.first_tokens)
    first = rng.randint(lo, hi)
    messages = [
        {"role": "system", "content": "You are a coding agent working in a large repository. " + make_text(rng, sizer, 300)},
    ]
    # --first-messages > 1: the first turn is an agent transcript (user / assistant alternating),
    # like the judge's conversations, instead of one giant user message.
    parts = max(1, args.first_messages)
    per = max((first - 300) // parts, 16)
    for i in range(parts):
        role = "user" if (parts - 1 - i) % 2 == 0 else "assistant"
        messages.append({"role": role, "content": make_text(rng, sizer, per)})
    out_lo, out_hi = parse_range(str(args.max_tokens))
    if args.stagger:
        time.sleep(ci * args.stagger)
    for turn in range(args.turns):
        if turn:
            messages.append({"role": "user", "content": make_text(rng, sizer, args.turn_tokens)})
        sent = messages
        if args.content_parts:
            sent = [
                {**m, "content": [{"type": "text", "text": m["content"]}]} if m["role"] == "user" else m for m in messages
            ]
        payload = {
            "model": args.model,
            "messages": sent,
            "max_tokens": rng.randint(out_lo, out_hi),
            "temperature": args.temperature,
            "ignore_eos": not args.no_ignore_eos,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if args.tools:
            payload["tools"] = [
                {"type": "function", "function": {"name": f"tool_{i}", "description": f"Run step {i} of the build.",
                                                  "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}}}
                for i in range(args.tools)
            ]
        path = "/v1/chat/completions"
        if args.raw_completions:
            # the prompt as rendered text, like a client that applies the chat template itself
            payload = {k: v for k, v in payload.items() if k not in ("messages", "tools")}
            payload["prompt"] = render_prompt(args.template_dir, messages)
            path = "/v1/completions"
        r = Result(ci, turn)
        r.t_start = time.perf_counter()
        try:
            text, usage, t_first, t_last, chunks = stream_chat(args.url, payload, args.timeout, path)
            r.t_end = time.perf_counter()
            r.chunks = chunks
            r.e2e = r.t_end - r.t_start
            if usage:
                r.prompt_tokens = usage.get("prompt_tokens")
                r.completion_tokens = usage.get("completion_tokens")
                r.cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            if t_first is not None:
                r.ttft = t_first - r.t_start
                if r.completion_tokens and r.completion_tokens > 1 and t_last > t_first:
                    r.decode_tps = (r.completion_tokens - 1) / (t_last - t_first)
            messages.append({"role": "assistant", "content": text})
        except Exception as e:  # noqa: BLE001
            r.t_end = time.perf_counter()
            r.error = repr(e)[:300]
        with lock:
            results.append(r)
            print(
                f"t={r.t_end - t0:7.1f}s conv={ci:2d} turn={turn} prompt={r.prompt_tokens} cached={r.cached_tokens} "
                f"completion={r.completion_tokens} ttft={_f(r.ttft)}s decode={_f(r.decode_tps, 1)} tok/s "
                f"e2e={_f(r.e2e)}s chunks={r.chunks}" + (f" ERROR {r.error}" if r.error else ""),
                flush=True,
            )
        if r.error and not args.keep_going:
            return


def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def _pct(vals, p):
    vals = sorted(vals)
    if not vals:
        return None
    k = min(len(vals) - 1, max(0, int(round(p / 100 * (len(vals) - 1)))))
    return vals[k]


def summarize(results, wall, args):
    ok = [r for r in results if r.error is None]
    out_tokens = sum(r.completion_tokens or 0 for r in ok)
    print("\n=== summary ===")
    print(f"requests ok={len(ok)} failed={len(results) - len(ok)} wall={wall:.1f}s")
    print(f"total output tokens={out_tokens}  output throughput={out_tokens / wall:.1f} tok/s")
    counts = sorted({r.completion_tokens for r in ok})
    print(f"completion token counts seen: {counts} (expected {args.max_tokens})")
    for turn in range(args.turns):
        rs = [r for r in ok if r.turn == turn]
        if not rs:
            continue
        ttft = [r.ttft for r in rs if r.ttft is not None]
        dec = [r.decode_tps for r in rs if r.decode_tps is not None]
        pt = [r.prompt_tokens or 0 for r in rs]
        ct = [r.cached_tokens or 0 for r in rs]
        print(
            f"turn {turn}: n={len(rs)} prompt_tokens mean={statistics.mean(pt):.0f} cached mean={statistics.mean(ct):.0f} "
            f"TTFT mean={_f(statistics.mean(ttft) if ttft else None)} p50={_f(_pct(ttft, 50))} max={_f(max(ttft) if ttft else None)} s  "
            f"decode tok/s mean={_f(statistics.mean(dec) if dec else None, 1)} p50={_f(_pct(dec, 50), 1)} min={_f(min(dec) if dec else None, 1)}"
        )
    dec = [r.decode_tps for r in ok if r.decode_tps is not None]
    ttft = [r.ttft for r in ok if r.ttft is not None]
    if dec:
        print(f"all turns: decode tok/s per request mean={statistics.mean(dec):.1f} p10={_pct(dec, 10):.1f} p90={_pct(dec, 90):.1f}")
    if ttft:
        print(f"all turns: TTFT mean={statistics.mean(ttft):.3f}s p90={_pct(ttft, 90):.3f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="default")
    ap.add_argument("--conversations", type=int, default=4, help="concurrent conversations")
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--first-tokens", default="8000", help="first-turn prompt tokens, N or LO-HI")
    ap.add_argument("--turn-tokens", type=int, default=1000, help="new user tokens per later turn")
    ap.add_argument("--max-tokens", default="220", help="output tokens per turn, N or LO-HI (drawn per request)")
    ap.add_argument("--first-messages", type=int, default=1, help="split the first turn into this many alternating messages")
    ap.add_argument("--content-parts", action="store_true", help='send user content as [{"type": "text", ...}] parts')
    ap.add_argument("--raw-completions", action="store_true", help="render the chat template in the client and POST the text to /v1/completions")
    ap.add_argument("--template-dir", default="/work/serving/rig/models/muse-L5-rank32", help="tokenizer dir for --raw-completions")
    ap.add_argument("--tools", type=int, default=0, help="attach this many function tool definitions to every request")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--no-ignore-eos", action="store_true")
    ap.add_argument("--stagger", type=float, default=0.0, help="seconds between conversation starts")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--keep-going", action="store_true", help="continue a conversation after an error")
    ap.add_argument("--tokenizer", default="/work/serving/rig/hf/target/tokenizer.json")
    ap.add_argument("--json", help="write per-request results here")
    args = ap.parse_args()
    if args.raw_completions:
        # load the template tokenizer before any conversation thread needs it (the import is not thread-safe)
        render_prompt(args.template_dir, [{"role": "user", "content": "warm"}])

    sizer = Sizer(args.tokenizer)
    results, lock = [], threading.Lock()
    t0 = time.perf_counter()
    threads = [
        threading.Thread(target=run_conversation, args=(ci, args, sizer, results, lock, t0), daemon=True)
        for ci in range(args.conversations)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    summarize(results, wall, args)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"args": vars(args), "wall": wall, "results": [{k: getattr(r, k) for k in Result.__slots__} for r in results]}, f, indent=1)


if __name__ == "__main__":
    main()
