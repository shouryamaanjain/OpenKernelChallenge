"""Server-level check: a text prompt and its token ids must be the same request.

    python text_vs_ids.py [--port 30000] [--tokenizer DIR] [--turns 5] [--chars 300000]
Grows a rendered conversation turn by turn; each turn goes to /generate once as text and once as
input_ids (tokenized here with the plain tokenizer). The ids request must find all but its last
token in the prefix cache the text request just filled, which shows the server tokenized the text
to the same ids. Output agreement is printed for information only: the two requests prefill
different spans, and dummy weights flip near-ties. Run inside okc-serve against a rig server.
"""
import argparse
import glob
import json
import random
import time
import urllib.request

from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=30000)
ap.add_argument("--tokenizer", default="/work/serving/rig/models/muse-L5-rank32")
ap.add_argument("--turns", type=int, default=5)
ap.add_argument("--chars", type=int, default=300000)
ap.add_argument("--seed", type=int, default=3)
args = ap.parse_args()
tok = AutoTokenizer.from_pretrained(args.tokenizer)
rng = random.Random(args.seed)
files = sorted(glob.glob("/work/serving/sglang/python/sglang/srt/**/*.py", recursive=True))
rng.shuffle(files)
body = ""
while len(body) < args.chars:
    body += open(files.pop()).read()


def post(payload):
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}/generate", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as r:
        out = json.loads(r.read())
    return out, time.perf_counter() - t0


sp = {"max_new_tokens": 12, "temperature": 0, "ignore_eos": True}
msgs = [{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": body[: args.chars]}]
ok = True
for turn in range(args.turns):
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok([text])["input_ids"][0]
    a, ta = post({"text": text, "sampling_params": sp})
    b, tb = post({"input_ids": ids, "sampling_params": sp})
    pa, pb = a["meta_info"]["prompt_tokens"], b["meta_info"]["prompt_tokens"]
    same = pa == pb == len(ids) and b["meta_info"].get("cached_tokens") == len(ids) - 1
    ok &= same
    print(f"turn {turn}: chars {len(text)} prompt_tokens text {pa} ids {pb} local {len(ids)} | text request {ta * 1e3:.0f} ms, ids request {tb * 1e3:.0f} ms | "
          f"cached {a['meta_info'].get('cached_tokens')}/{b['meta_info'].get('cached_tokens')} | same outputs: {a['output_ids'] == b['output_ids']}")
    msgs.append({"role": "assistant", "content": a["text"]})
    msgs.append({"role": "user", "content": body[rng.randrange(len(body) - 4000) :][:3400]})
print("PASS" if ok else "FAIL")
