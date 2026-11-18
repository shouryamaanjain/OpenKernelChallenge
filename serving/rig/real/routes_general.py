#!/usr/bin/env python3
"""Record expert routing of long NON-coding prompts on the paged real-model server (rig-only).

Counterpart of routes_long.py for the question "is the expert-load skew a property of the model or of
coding-agent traffic?". Run inside okc-real against a server started as in record_place.sh:
    python -I /work/serving/rig/real/routes_general.py --run gen1 --tokens 32000 [--dry-run] [--only wiki_a,chat_a]

One chat request (max_tokens 1) per prompt, built from small public datasets under
/work/serving/rig/traces/general (downloaded Nov 14; none of it is code):
  wiki_*    Salesforce/wikitext (wikitext-103 test): encyclopedia articles in one user message
  chat_*    HuggingFaceH4/ultrachat_200k (test_sft): dialogues as real user/assistant turns
  news_*    abisee/cnn_dailymail 3.0.0 test: "summarize" turns with the reference highlights as replies
  inst_*    databricks/databricks-dolly-15k: instruction (+context) / response turns
  math      openai/gsm8k test + allenai/sciq test: question / worked answer turns
  book_*    Project Gutenberg: Pride and Prejudice, Moby Dick (en), Les Miserables (fr), Don Quijote (es), Faust (de)
  multi_*   facebook/xnli test sentences in zh ar hi / ru th es de fr, as translation-style turns
rid rec::<run>::<name>::000 -> /nvme/records/<run>/<name>/000/record.safetensors (prompt_tail_experts).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import driver as D  # noqa: E402

SYSTEM = {"role": "system", "content": "You are a helpful assistant."}


def parquet_rows(path, columns):
    import pyarrow.parquet as pq

    return pq.read_table(path, columns=columns).to_pylist()


def turns(pairs):
    out = []
    for q, a in pairs:
        out.append({"role": "user", "content": q})
        out.append({"role": "assistant", "content": a})
    return out


def wiki(root, start):
    rows = parquet_rows(os.path.join(root, "wikitext/wikitext-103-raw-v1/test-00000-of-00001.parquet"), ["text"])
    lines = [r["text"] for r in rows[start:]]
    # One message per ~40 lines so the cut lands on a message boundary.
    return [{"role": "user", "content": "".join(lines[i : i + 40])} for i in range(0, len(lines), 40)]


def chat(root, start):
    rows = parquet_rows(os.path.join(root, "ultrachat/data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet"), ["messages"])
    out = []
    for r in rows[start:]:
        out.extend({"role": m["role"], "content": m["content"]} for m in r["messages"])
    return out


def news(root, start):
    rows = parquet_rows(os.path.join(root, "cnn/3.0.0/test-00000-of-00001.parquet"), ["article", "highlights"])
    return turns(("Summarize this article in a few bullet points.\n\n" + r["article"], r["highlights"]) for r in rows[start:])


def inst(root, start):
    pairs = []
    with open(os.path.join(root, "dolly/databricks-dolly-15k.jsonl")) as f:
        for i, line in enumerate(f):
            if i < start:
                continue
            r = json.loads(line)
            q = r["instruction"] + ("\n\n" + r["context"] if r["context"] else "")
            pairs.append((q, r["response"]))
    return turns(pairs)


def math(root, start):
    g = parquet_rows(os.path.join(root, "gsm8k/main/test-00000-of-00001.parquet"), ["question", "answer"])
    s = parquet_rows(os.path.join(root, "sciq/data/test-00000-of-00001.parquet"), ["question", "correct_answer", "support"])
    pairs = []
    for a, b in zip(g[start:], s[start:]):
        pairs.append((a["question"], a["answer"]))
        pairs.append((b["question"], (b["support"] + " " if b["support"] else "") + "Answer: " + b["correct_answer"]))
    return turns(pairs)


def book(root, name, skip_chars):
    with open(os.path.join(root, "gutenberg", name), encoding="utf-8") as f:
        text = f.read()
    text = text[skip_chars:]
    # ~6000 characters per message so the cut lands on a message boundary.
    return [{"role": "user", "content": text[i : i + 6000]} for i in range(0, len(text), 6000)]


def multi(root, langs, start):
    per = [parquet_rows(os.path.join(root, f"xnli/{l}/test-00000-of-00001.parquet"), ["premise", "hypothesis"]) for l in langs]
    pairs = []
    for i in range(start, min(len(p) for p in per)):
        for rows in per:
            pairs.append((rows[i]["premise"], rows[i]["hypothesis"]))
    return turns(pairs)


def merge_user_runs(msgs):
    """Consecutive user messages (documents) become one message; the template expects alternation."""
    out = []
    for m in msgs:
        if out and out[-1]["role"] == "user" and m["role"] == "user":
            out[-1] = {"role": "user", "content": out[-1]["content"] + m["content"]}
        else:
            out.append(dict(m))
    return out


def prompts(root):
    return {
        "wiki_a": lambda: wiki(root, 0),
        "wiki_b": lambda: wiki(root, 2200),
        "chat_a": lambda: chat(root, 0),
        "chat_b": lambda: chat(root, 4000),
        "news_a": lambda: news(root, 0),
        "news_b": lambda: news(root, 6000),
        "inst_a": lambda: inst(root, 0),
        "inst_b": lambda: inst(root, 8000),
        "math": lambda: math(root, 0),
        "book_en_a": lambda: book(root, "pg1342.txt", 30000),
        "book_en_b": lambda: book(root, "pg2701.txt", 60000),
        "book_fr": lambda: book(root, "pg17489.txt", 30000),
        "book_es": lambda: book(root, "pg2000.txt", 60000),
        "book_de": lambda: book(root, "pg2229.txt", 10000),
        "multi_a": lambda: multi(root, ["zh", "ar", "hi"], 0),
        "multi_b": lambda: multi(root, ["ru", "th", "es", "de", "fr"], 0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tokens", type=int, default=32000)
    ap.add_argument("--only", help="comma-separated prompt names")
    ap.add_argument("--port", type=int, default=30100)
    ap.add_argument("--records", default="/nvme/records")
    ap.add_argument("--root", default="/work/serving/rig/traces/general")
    ap.add_argument("--model", default="/nvme/muse")
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    counter = D.Counter(args.model)
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    table = prompts(args.root)
    names = args.only.split(",") if args.only else list(table)
    for name in names:
        out_dir = os.path.join(args.records, args.run, name, "000")
        if os.path.exists(os.path.join(out_dir, "manifest.json")):
            print(f"[{name}] already recorded", flush=True)
            continue
        msgs = table[name]()
        lo, hi = 1, min(len(msgs), 4000)  # largest k with count(msgs[:k]) <= --tokens
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if counter.count([SYSTEM] + merge_user_runs(msgs[:mid]), None) <= args.tokens:
                lo = mid
            else:
                hi = mid - 1
        k = lo
        while k > 1 and msgs[k - 1]["role"] == "assistant":
            k -= 1
        final = [SYSTEM] + merge_user_runs(msgs[:k])
        n_prompt = counter.count(final, None)
        print(f"[{name}] {k} source messages -> {len(final)} chat messages, {n_prompt} tokens" + (" (dry run)" if args.dry_run else ""), flush=True)
        if args.dry_run:
            continue
        body = {
            "model": "default", "messages": final, "max_tokens": 1, "temperature": 0, "ignore_eos": True,
            "chat_template_kwargs": {"current_date": D.CURRENT_DATE}, "rid": f"rec::{args.run}::{name}::000",
        }
        t0 = time.time()
        resp = D.post(url, body, args.timeout)
        u = resp.get("usage", {})
        print(f"[{name}] prompt {u.get('prompt_tokens')} in {(time.time() - t0) / 60:.1f} min", flush=True)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "driver.json"), "w") as f:
            json.dump({"name": name, "messages": len(final), "prompt_tokens": u.get("prompt_tokens")}, f)


if __name__ == "__main__":
    main()
