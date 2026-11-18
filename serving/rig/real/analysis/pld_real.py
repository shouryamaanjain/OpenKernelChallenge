#!/usr/bin/env python3
"""Prompt-lookup drafting on Muse Spark Open's own recorded replies (CPU only).

    python -I /work/serving/rig/real/analysis/pld_real.py /nvme/records/night1 [--baseline 4.05]
Same simulation as rig/traces/pld_sim.py (verify block of 1 known token + 7 drafts, a draft is
accepted up to its first mismatch with the recorded greedy reply), but on real prompt/output
token ids. Reports per minimum match length: how often a lookup draft exists, how many tokens a
lookup step emits, and the distribution of accepted drafts. Also reports how much of the reply
lies in copied runs (maximal spans reproduced by consecutive fully accepted lookups).
"""
import argparse
import collections
import glob
import os
import sys

from safetensors import safe_open

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "traces"))
from pld_sim import BLOCK_DRAFTS, Index  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--ns", default="16,12,8,5,3")
    ap.add_argument("--baseline", type=float, default=4.05)
    args = ap.parse_args()
    ns = sorted((int(x) for x in args.ns.split(",")), reverse=True)
    files = sorted(glob.glob(os.path.join(args.root, "*", "*", "record.safetensors")))
    stats = {t: collections.Counter() for t in ns}
    hist = {t: collections.Counter() for t in ns}
    turns = toks = 0
    plen = []
    for f in files:
        with safe_open(f, framework="np") as d:
            prompt = d.get_tensor("prompt_ids").tolist()
            reply = d.get_tensor("output_ids").tolist()
        if len(reply) < 16:
            continue
        turns += 1
        toks += len(reply)
        plen.append(len(prompt))
        idx = Index(ns)
        for t in prompt:
            idx.append(t)
        idx.append(reply[0])
        props = []
        for p in range(1, len(reply) + 1):
            props.append({t: idx.propose(t) for t in ns})
            if p < len(reply):
                idx.append(reply[p])
        for t in ns:
            p = 1
            while p < len(reply):
                n, draft = props[p - 1][t]
                if n:
                    a = 0
                    while a < len(draft) and p + a < len(reply) and draft[a] == reply[p + a]:
                        a += 1
                    emitted = min(a + 1, len(reply) - p)
                    stats[t]["lookup_steps"] += 1
                    stats[t]["lookup_tokens"] += emitted
                    hist[t][a] += 1
                    p += emitted
                else:
                    emitted = min(args.baseline, len(reply) - p)
                    stats[t]["model_steps"] += 1
                    stats[t]["model_tokens"] += emitted
                    p += max(1, int(round(emitted)))
    plen.sort()
    print(f"turns {turns}  reply tokens {toks}  prompt tokens median {plen[len(plen) // 2]} max {plen[-1]}")
    print(f"baseline (model drafter alone, published): {args.baseline:.2f} tokens/step")
    print("min match | lookup steps (share) | tokens/step on lookup steps | tokens from lookup steps | accepted 0 / 1-3 / 4-6 / 7 | blended tok/step | vs baseline")
    for t in ns:
        s, h = stats[t], hist[t]
        ls, lt, ms, mt = s["lookup_steps"], s["lookup_tokens"], s["model_steps"], s["model_tokens"]
        tot = sum(h.values()) or 1
        blended = (lt + mt) / max(ls + ms, 1)
        print(f"  n >= {t:2d}  | {ls:5d} ({ls / max(ls + ms, 1):5.1%})      | {lt / max(ls, 1):5.2f}"
              f"                       | {lt / max(lt + mt, 1):5.1%}                   | "
              f"{h[0] / tot:5.1%} / {sum(h[k] for k in (1, 2, 3)) / tot:5.1%} / {sum(h[k] for k in (4, 5, 6)) / tot:5.1%} / {h[7] / tot:5.1%}"
              f" | {blended:5.2f}            | {blended / args.baseline - 1:+.1%}")


if __name__ == "__main__":
    main()
