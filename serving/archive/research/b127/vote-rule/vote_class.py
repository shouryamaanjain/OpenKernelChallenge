#!/usr/bin/env python3
"""b127 vote-rule: where a vote rule gains or loses v the consensus rule on the 76 assistant spans. CPU only.

    cd /home/ubuntu/okc-work/serving && python3 -B research/b127/vote-rule/vote_class.py "same,512,chain,0.67,0.999,0.5" ...

Each verify step is charged to the class of the FIRST token it proposes (the token after the anchor):
  header   : `<start>`, "assistant", the recipient header, `<msg>` (prefilled in a real reply; R17-style replay charges them)
  open8    : the first 8 content tokens after `<msg>`
  scaffold : later tool-call tokens outside JSON string values (keys, quotes, braces, end token)
  argument : later tool-call tokens inside JSON string values
  prose    : later commentary tokens
Split by span kind (commentary / tool call) and position (first 50 tokens / later).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vote_eval as VE  # noqa: E402
from vote_eval import CR, SP  # noqa: E402

TJ = json.load(open("/opt/dlami/nvme/okc/muse/tokenizer.json"))
INV = {v: k for k, v in TJ["model"]["vocab"].items()}
for t in TJ.get("added_tokens", []):
    INV[t["id"]] = t["content"]


def tok_str(i):
    return INV.get(int(i), "?").replace("Ġ", " ").replace("Ċ", "\n")


def classify_span(ids, s):
    """class per token position start .. start + L - 1 (list of str)."""
    i = s["start"]
    j = i + 2
    while ids[j] != SP.MSG:
        j += 1
    tool = "commentary" not in "".join(tok_str(x) for x in ids[i + 2: j])
    cls = []
    in_str = esc = False
    after_colon = False
    value = False
    for p in range(i, i + s["L"]):
        if p <= j:
            cls.append("header")
            continue
        n = p - j - 1
        t = tok_str(ids[p])
        if n < 8:
            c = "open8"
        elif not tool:
            c = "prose"
        else:
            c = "argument" if (in_str and value) else "scaffold"
        cls.append(c)
        if tool:  # JSON state after this token
            for ch in t:
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                        after_colon = False
                else:
                    if ch == '"':
                        in_str = True
                        value = after_colon
                    elif ch == ":":
                        after_colon = True
                    elif ch in ",{[":
                        after_colon = False
    return ("tool" if tool else "commentary"), cls


def main():
    P, F = VE.load()
    S, sp = CR.make_sets(P, F)
    s4 = [k for k in S if k.startswith("4 ")][0]
    units = S[s4]
    rules = [("consensus", VE.cons_acc), ("union", VE.union_acc)]
    aligned = "--aligned" in sys.argv
    if aligned:
        from vote_fixed import seq_aligned
    for arg in [a for a in sys.argv[1:] if not a.startswith("--")]:
        f, K, mode, th, fa, fs = arg.split(",")
        rules.append((arg, lambda r, c=(f, int(K), mode, float(th), float(fa), float(fs)): VE.rule_acc(r, *c)))
    meta = []
    for (r, _, _), s in zip(units, sp):
        kind, cls = classify_span(SP.prompt_ids(s["rec"]), s)
        meta.append((kind, cls))
    tab = {}
    for nm, accf in rules:
        cache = {}
        for (r, _, _), s, (kind, cls) in zip(units, sp, meta):
            if id(r) not in cache:
                cache[id(r)] = accf(r)[0]
            acc = cache[id(r)]
            if aligned:
                _, _, vis = seq_aligned(acc, s["k0"] + 3, s["L"] - 2)
            else:
                _, _, vis = SP.seq_span(acc, s["k0"], s["L"])
            for k in vis:
                q = k - s["k0"]  # anchor offset from the token before `<start>`; proposes the token at start + q
                c = cls[q] if q < len(cls) else "end"
                key = (kind, c, "first50" if (q - 3 if aligned else q) < 50 else "later")
                tab.setdefault(key, {}).setdefault(nm, 0)
                tab[key][nm] += 1
    names = [nm for nm, _ in rules]
    print("steps charged by class (kind, class of first proposed token, position); columns: " + " | ".join(names))
    tot = {nm: 0 for nm in names}
    for key in sorted(tab):
        row = [tab[key].get(nm, 0) for nm in names]
        for nm, v in zip(names, row):
            tot[nm] += v
        d = "  ".join(f"{v - row[0]:+d}" for v in row[2:])
        print(f"   {key[0]:<10} {key[1]:<9} {key[2]:<8} " + " ".join(f"{v:>5}" for v in row) + f"   vote - cons: {d}")
    print("   total                         " + " ".join(f"{tot[nm]:>5}" for nm in names))
    # by span kind only
    for kind in ("commentary", "tool"):
        row = [sum(v.get(nm, 0) for k, v in tab.items() if k[0] == kind) for nm in names]
        print(f"   {kind:<10} all " + " ".join(f"{v:>5}" for v in row))


if __name__ == "__main__":
    main()
