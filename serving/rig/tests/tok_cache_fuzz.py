"""Differential test of the cached text-prompt encode against the tokenizer itself.

    PYTHONPATH=<tree>/python python tok_cache_fuzz.py TOKENIZER_DIR [--rounds 300] [--seed 0] [--piece 0]
Builds growing prompts (rendered chat conversations, plain transcripts, texts with added tokens
and their fragments, diverging edits of earlier prompts) and checks that
encode_prompt_text(tok, text) == tok([text])["input_ids"][0] for every one, with a warm cache.
--piece N overrides the cache piece size (small values stress the cut logic). Run inside okc-serve.
"""
import argparse
import glob
import os
import random
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("tokenizer")
ap.add_argument("--rounds", type=int, default=300)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--piece", type=int, default=0)
ap.add_argument("--min-chars", type=int, default=64)
ap.add_argument("--budget", type=int, default=0, help="cache token budget (small values force evictions)")
ap.add_argument("--entry", type=int, default=0, help="largest cached entry in tokens")
ap.add_argument("--files", default="/work/serving/sglang/**/*.*")
args = ap.parse_args()
os.environ["SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS"] = str(args.min_chars)

from transformers import AutoTokenizer  # noqa: E402

from sglang.srt.entrypoints.openai import parallel_prompt_encode as P  # noqa: E402

if args.piece:
    P._SEGMENT_CACHE_PIECE_CHARS = args.piece
    P._MIN_CHUNK_CHARS = min(P._MIN_CHUNK_CHARS, args.piece)

if args.budget:
    P._SEGMENT_CACHE_MAX_TOKENS = args.budget
if args.entry:
    P._SEGMENT_CACHE_MAX_ENTRY_TOKENS = args.entry
tok = AutoTokenizer.from_pretrained(args.tokenizer)
backend = tok._tokenizer
plan = P._plan_for(tok)
print("plan:", None if plan is None else dict(pattern=plan[2] is not None, npattern=plan[3] is not None, intra=plan[4] is not None),
      "| piece chars:", P._SEGMENT_CACHE_PIECE_CHARS)
added = [t.content for t in backend.get_added_tokens_decoder().values()]
rng = random.Random(args.seed)
files = [f for f in glob.glob(args.files, recursive=True) if os.path.isfile(f) and os.path.getsize(f) < 400000]
rng.shuffle(files)
corpus = []
for f in files[:400]:
    try:
        corpus.append(open(f, encoding="utf-8").read())
    except (UnicodeDecodeError, OSError):
        pass
print("corpus files:", len(corpus), "chars:", sum(map(len, corpus)))
WEIRD = list("'’`\"/\\.,;:!?-_=+*&^%$#@~|<>()[]{}") + list("éÉßǅʰ中文かな한글עبθж́̈\U0001f600‍  　 \r\t") + [
    "'s", "'RE", "\r\n", "\n\n", "  ", " \n", "\n ", "//", "/\n", "<|", "|>", "<|eo", "t|>", "<", "|"]


def chunk(n):
    doc = rng.choice(corpus)
    s = rng.randrange(max(1, len(doc) - n))
    return doc[s : s + n]


def noise(n):
    return "".join(rng.choice(WEIRD) if rng.random() < 0.3 else rng.choice("abc XYZ 019\n") for _ in range(n))


def piece():
    r = rng.random()
    if r < 0.6:
        return chunk(rng.choice([30, 400, 3000, 20000]))
    if r < 0.8:
        return noise(rng.choice([5, 60, 600]))
    if r < 0.93:
        return rng.choice(added)
    a = rng.choice(added)
    return a[: rng.randrange(1, len(a))] if rng.random() < 0.5 else a[rng.randrange(1, len(a)) :]


checked = bad = 0
t_ref = t_new = 0.0


def check(text, label):
    global checked, bad, t_ref, t_new
    t0 = time.perf_counter()
    ref = tok([text])["input_ids"][0]
    t1 = time.perf_counter()
    got = P.encode_prompt_text(tok, text)
    t2 = time.perf_counter()
    t_ref += t1 - t0
    t_new += t2 - t1
    checked += 1
    if list(got) != list(ref) or not isinstance(got, list) or (got and type(got[0]) is not int):
        bad += 1
        if bad <= 5:
            i = next((k for k, (x, y) in enumerate(zip(got, ref)) if x != y), min(len(got), len(ref)))
            print(f"MISMATCH [{label}] len(text)={len(text)} tokens {len(got)} vs {len(ref)} first diff at token {i}: "
                  f"{tok.convert_ids_to_tokens(list(ref[max(0, i - 3) : i + 4]))} vs {tok.convert_ids_to_tokens(list(got[max(0, i - 3) : i + 4]))}")


for r in range(args.rounds):
    kind = rng.choice(["chat", "plain", "mixed", "mixed"])
    if kind == "chat":
        msgs = [{"role": "system", "content": chunk(2000)}, {"role": "user", "content": "".join(piece() for _ in range(rng.randrange(1, 6)))}]
        for turn in range(rng.randrange(1, 6)):
            check(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), "chat")
            msgs.append({"role": "assistant", "content": chunk(600)})
            msgs.append({"role": "user", "content": "".join(piece() for _ in range(rng.randrange(1, 4)))})
    else:
        text = ""
        history = []
        for turn in range(rng.randrange(2, 8)):
            n = rng.randrange(1, 5)
            text += "".join(piece() if kind == "mixed" else chunk(rng.choice([200, 3000, 30000])) for _ in range(n))
            check(text, kind)
            history.append(text)
            if rng.random() < 0.3 and len(text) > 10:
                # an earlier prompt cut at an arbitrary character and continued differently
                base = rng.choice(history)
                cut = rng.randrange(1, len(base))
                check(base[:cut] + piece(), kind + "-diverge")
                check(base[cut:], kind + "-suffix")
    if (r + 1) % 50 == 0:
        print(f"round {r + 1}: prompts {checked} mismatches {bad} | reference {t_ref:.1f}s cached path {t_new:.1f}s")
        sys.stdout.flush()
enc = P._segment_encoder_for(tok)
print(f"DONE prompts {checked} mismatches {bad} | reference {t_ref:.1f}s cached path {t_new:.1f}s | cache entries {len(enc.cache)} tokens {enc.cached_tokens}")
sys.exit(1 if bad else 0)
