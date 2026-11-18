"""Cached chat-prompt encoding must return exactly tokenizer.encode's ids.

    cd /tmp && PYTHONPATH=/work/serving/wt-moe/python python test_prompt_encode_cache.py [--convs 40]
Multi-turn conversations rendered with the model's chat template (growing prompts, like the judge's
agentic workload), plus adversarial contents: special-token strings and fragments of them inside
messages, whitespace at message edges, empty messages, non-ASCII text. Also times a 13-turn
conversation with a 74K-token first turn, and forces cache evictions with a tiny cache.
"""
import argparse
import random
import sys
import time

sys.path.insert(0, "/work/serving/rig")
import agentic_load as A  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from sglang.srt.entrypoints.openai import parallel_prompt_encode as P  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--convs", type=int, default=40)
ap.add_argument("--model", default="/work/serving/rig/models/muse-L5-rank32")
args = ap.parse_args()
tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
sizer = A.Sizer("/work/serving/rig/hf/target/tokenizer.json")
plan = P._plan_for(tok)
assert plan is not None, "no plan for this tokenizer: nothing to test"
specials = [t.content for t in tok._tokenizer.get_added_tokens_decoder().values() if t.content]
print(f"added tokens: {len(specials)}, e.g. {specials[:3]} ... {specials[-2:]}")
rng = random.Random(0)
ODD = ["", " ", "\n", "\n\n", "  leading", "trailing  ", "\ttab", "naïve café 東京 😀", "<|", "|>", "<", "<|reserved_special",
       "_token_5|>", "a<|b|>c"]


def content(n_tokens):
    text = A.make_text(rng, sizer, n_tokens)
    for _ in range(rng.randint(0, 4)):
        piece = rng.choice(specials + ODD + [s[: rng.randint(1, len(s))] for s in rng.sample(specials, 2)])
        i = rng.randint(0, len(text))
        text = text[:i] + piece + text[i:]
    return rng.choice(ODD[:6]) + text + rng.choice(ODD[:6]) if rng.random() < 0.3 else text


def check(text, where):
    for kw in ({}, {"add_special_tokens": False}):
        want = tok.encode(text, **kw)
        got = P.parallel_prompt_encode(tok, text, kw)
        assert list(got) == want, f"MISMATCH {where} {kw}: {len(got)} vs {len(want)} ids"
        got2 = P.parallel_prompt_encode(tok, text, kw)  # now fully cached
        assert list(got2) == want, f"MISMATCH (cached) {where} {kw}"


n = 0
for ci in range(args.convs):
    msgs = [{"role": "system", "content": content(rng.randint(50, 600))},
            {"role": "user", "content": content(rng.choice([9000, 12000, 20000, 40000]))}]
    for turn in range(rng.randint(2, 5)):
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        check(text, f"conv {ci} turn {turn}")
        n += 1
        msgs.append({"role": "assistant", "content": content(rng.randint(1, 300))})
        msgs.append({"role": "user", "content": content(rng.randint(1, 900))})
print(f"equal on {n} prompts of {args.convs} conversations (each with and without add_special_tokens, cold and cached)")

# evictions: a cache too small for one conversation still has to be exact
old = P._SEGMENT_CACHE_MAX_TOKENS
P._SEGMENT_CACHE_MAX_TOKENS = 20000
for ci in range(6):
    msgs = [{"role": "user", "content": content(12000)}]
    for turn in range(3):
        check(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), f"evict conv {ci} turn {turn}")
        msgs += [{"role": "assistant", "content": content(200)}, {"role": "user", "content": content(700)}]
P._SEGMENT_CACHE_MAX_TOKENS = old
print("equal with a 20K-token cache (forced evictions)")

# timing: the judge's shape
msgs = [{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": A.make_text(rng, sizer, 74000)}]
t_plain = t_cached = 0.0
for turn in range(13):
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    t0 = time.perf_counter(); want = tok.encode(text); t1 = time.perf_counter()
    got = P.parallel_prompt_encode(tok, text, {}); t2 = time.perf_counter()
    assert list(got) == want
    if turn in (0, 1, 12):
        print(f"turn {turn:2d}: {len(want)} tokens, tokenizer.encode {(t1 - t0) * 1e3:6.1f} ms, cached path {(t2 - t1) * 1e3:6.1f} ms")
    t_plain += t1 - t0
    t_cached += t2 - t1
    msgs += [{"role": "assistant", "content": A.make_text(rng, sizer, 220)}, {"role": "user", "content": A.make_text(rng, sizer, 753)}]
print(f"13 turns: tokenizer.encode {t_plain * 1e3:.0f} ms, cached path {t_cached * 1e3:.0f} ms")
