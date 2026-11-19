#!/usr/bin/env python3
"""ladder helper (b127): per-turn W / A / B reading of an aab directory (runs.jsonl from research/b118/aab.py).
    python3 -I research/b127/ladder/turns.py research/b118/aab3-cand25 [--only t00204/004]
For each turn: runs present, n_out, cached tokens, first B-v-A difference, both runs' own margins there (top-1 minus
top-2 logprob from output_top_logprobs), whether each run's emitted token there is its own top-1, the first <eot>
(200008) in each reply, W-v-A first difference (walk-only pair) with A's margin, and over ALL positions of all runs:
emitted token != API top-1 (with a logprob gap > 0) = RED."""
import json
import sys

EOT, EOTT, START, MSG = 200008, 200001, 200022, 200023
NAMES = {200001: "<eot_text>", 200007: "<eom>", 200008: "<eot>", 200022: "<start>", 200023: "<msg>",
         140680: "assistant", 21188: "tool"}


def nm(t):
    return NAMES.get(t, str(t))


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def margin(r, i):
    t = r["output_top_logprobs"][i]
    return t[0][0] - t[1][0], [(nm(x[1]), round(x[0], 3)) for x in t[:3]]


def first_eot(out):
    return next((i for i, x in enumerate(out) if x in (EOT, EOTT)), None)


def main():
    d = sys.argv[1]
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    runs = [json.loads(l) for l in open(f"{d}/runs.jsonl")]
    by = {}
    for r in runs:
        if only and r["turn"] != only:
            continue
        by.setdefault(r["turn"], []).append(r)
    red = []
    for t, rs in by.items():
        modes = [r["mode"] for r in rs]
        print(f"== {t}: runs {modes}; n_out {[r['n_out'] for r in rs]}; cached {[r['cached_tokens'] for r in rs]} / "
              f"prompt {[r['prompt_tokens'] for r in rs]}; steps {[r['spec_verify_ct'] for r in rs]}; finish "
              f"{[r['finish'].get('type') if isinstance(r['finish'], dict) else r['finish'] for r in rs]}")
        for r in rs:
            out, top = r["output_ids"], r["output_top_logprobs"]
            bad = []
            for i, (tok, tl) in enumerate(zip(out, top)):
                if tl and tl[0][1] != tok:
                    own = r["output_token_logprobs"][i][0]
                    if tl[0][0] - own > 0:
                        bad.append((i, nm(tok), own, nm(tl[0][1]), tl[0][0]))
            fe = first_eot(out)
            print(f"   run {r['k']} {r['mode']}: first <eot> at {fe} ({[nm(x) for x in out[fe:fe + 3]] if fe is not None else '-'}); "
                  f"emitted != own top-1 (with a gap): {len(bad)} {bad[:3]}")
            if bad:
                red.append(f"{t} run {r['k']} {r['mode']}: emitted != top-1 at {bad[:3]}")
        get = lambda m: next((r for r in rs if r["mode"] == m), None)
        W, A, B = get("W"), get("A"), get("B")
        for x, y, label in ((A, B, "B v A"), (W, A, "W v A"), (W, B, "B v W")):
            if x is None or y is None:
                print(f"   {label}: missing run")
                continue
            fd = first_diff(x["output_ids"], y["output_ids"])
            if fd is None:
                print(f"   {label}: IDENTICAL over {min(x['n_out'], y['n_out'])} tokens")
                continue
            mx, tx = margin(x, fd)
            my, ty = margin(y, fd)
            fe = first_eot(x["output_ids"][:fd + 1])
            where = "AFTER the reply's first <eot>" if fe is not None and fe < fd else (
                "AT the first <eot>" if fe == fd else "BEFORE the reply's first <eot>")
            y_top1 = y["output_top_logprobs"][fd][0][1] == y["output_ids"][fd]
            x_top1 = x["output_top_logprobs"][fd][0][1] == x["output_ids"][fd]
            print(f"   {label}: first diff {fd} ({where}; prefix tail {[nm(v) for v in x['output_ids'][max(0, fd - 4):fd]]}); "
                  f"{x['mode']} emitted {nm(x['output_ids'][fd])} (own top-1 {x_top1}), margin {mx:.3f} top3 {tx}; "
                  f"{y['mode']} emitted {nm(y['output_ids'][fd])} (own top-1 {y_top1}), margin {my:.3f} top3 {ty}")
            if label == "B v A" and mx > 0.5 and where == "BEFORE the reply's first <eot>":
                red.append(f"{t}: B v A part at {fd} BEFORE the first <eot> with A's margin {mx:.3f} > 0.5")
    print("RED FINDINGS:" if red else "no red finding in this reading", red)


if __name__ == "__main__":
    main()
