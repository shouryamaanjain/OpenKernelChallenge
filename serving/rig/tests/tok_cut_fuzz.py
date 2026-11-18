"""Fuzz the pre-token cut rule of parallel_prompt_encode on a tokenizer.

    python tok_cut_fuzz.py TOKENIZER_DIR [--texts 400] [--seed 0] [--files GLOB]
For random texts (and slices of real files) it checks, at every match of the module's intra-gap
cut pattern, that encode(text) == encode(text[:p]) + encode(text[p:]). Run inside okc-serve.
"""
import argparse
import glob
import json
import random
import sys

from transformers import AutoTokenizer

from sglang.srt.entrypoints.openai import parallel_prompt_encode as P

ALPHABET = (
    list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") * 3
    + list("0123456789") * 2
    + list(" " * 30 + "\n" * 10 + "\t\r" + "  　 \u0085\x0b\x0c")
    + list("'’`\"/\\.,;:!?-_=+*&^%$#@~|<>()[]{}")
    + list("éÉßøÅǅʰªº中文字かなカナ한글עבאبθΩжЖ")
    + list("́̈ा⃝")  # combining marks
    + list("\U0001f600‍️")
    + ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'RE", "\r\n", "\n\n", "  ", " \n", "\n ", "//", "/\n"]
)


def random_text(rng, n):
    return "".join(rng.choice(ALPHABET) for _ in range(n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tokenizer")
    ap.add_argument("--texts", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--files", default="")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    backend = tok._tokenizer
    cfg = json.loads(backend.to_str())
    print("pre_tokenizer tail:", json.dumps(cfg["pre_tokenizer"]["pretokenizers"][1:]))
    print("model:", {k: v for k, v in cfg["model"].items() if k not in ("vocab", "merges")})
    print("intra cut accepted by module:", P._intra_cut_safe(cfg))

    def enc(t):
        return backend.encode(t, add_special_tokens=False).ids

    rng = random.Random(args.seed)
    texts = [random_text(rng, rng.choice([40, 200, 1200])) for _ in range(args.texts)]
    for path in sorted(glob.glob(args.files, recursive=True)) if args.files else []:
        try:
            data = open(path, encoding="utf-8").read()
        except (UnicodeDecodeError, OSError):
            continue
        for _ in range(3):
            s = rng.randrange(max(1, len(data) - 3000))
            texts.append(data[s : s + 3000])
    cuts = bad = 0
    for t in texts:
        if any(m for m in [P._alternation([a.content for a in backend.get_added_tokens_decoder().values()]).search(t)] if m):
            continue
        full = enc(t)
        for m in P._INTRA_CUT.finditer(t):
            p = m.start()
            cuts += 1
            if enc(t[:p]) + enc(t[p:]) != full:
                bad += 1
                if bad <= 5:
                    print("MISMATCH at", p, repr(t[max(0, p - 12) : p]), "|", repr(t[p : p + 12]))
    print(f"texts {len(texts)} cut points {cuts} mismatches {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
