#!/usr/bin/env python3
"""Check the wt-lookup worker's prompt-lookup extension against the replay logs (rig-only). Inside okc-real:
    python /work/serving/rig/replay/wt_check.py [--root /nvme/replay]
For every logged verify step of runs wt<N>/model__none__r*, rebuilds what the kernel should have produced from
the request's OWN tokens only (history = recorded prompt + reply before the step's position, block[0..7] = the
step's bonus + drafter tokens), with the kernel's documented semantics (longest suffix match up to 16 tokens,
>= 3, most recent among equal lengths, ending in the history; continuation wraps into the block), and compares
it with the block positions 8..N-1 that were actually verified and with the kernel's match word.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from safetensors import safe_open

sys.path.insert(0, "/work/serving/rig/replay")
import replay as R  # noqa: E402

KMAX, MIN_MATCH, NUM_GIVEN, WINDOW = 16, 3, 8, 1 << 16


def kernel_ref(hist, block):
    end = len(hist)
    begin = max(end - (WINDOW - len(block)), 0)
    q = [block[NUM_GIVEN - 1 - i] if i < NUM_GIVEN else (int(hist[end - 1 - (i - NUM_GIVEN)]) if end - 1 - (i - NUM_GIVEN) >= begin else -1)
         for i in range(KMAX)]
    cand = np.nonzero(hist[begin:end] == q[0])[0] + begin
    best = -1
    if cand.size:
        length = np.ones(cand.size, dtype=np.int64)
        alive = np.ones(cand.size, dtype=bool)
        for l in range(1, KMAX):
            idx = cand - l
            ok = alive & (idx >= begin)
            ok[ok] = hist[idx[ok]] == q[l]
            alive = ok
            length += alive
        good = length >= MIN_MATCH
        if good.any():
            key = (length[good] << 32) | cand[good]
            best = int(key.max())
    out = list(block)
    if best >= 0:
        me = best & 0xFFFFFFFF
        for k in range(NUM_GIVEN, len(block)):
            pos = me + 1 + (k - NUM_GIVEN)
            out[k] = int(hist[pos]) if pos < end else out[pos - end]
    return best, out


def load(d):
    turns = {}
    for p in sorted(glob.glob(os.path.join(d, "t*_*.jsonl"))):
        turns[os.path.basename(p)[:-6]] = [e for e in map(json.loads, open(p)) if not e.get("overrun")]
    drv = {}
    if os.path.exists(os.path.join(d, "driver.jsonl")):
        for l in open(os.path.join(d, "driver.jsonl")):
            x = json.loads(l)
            drv[f"{x['conv']}_{x['turn']}"] = x
    errs = sum(len(json.loads(l)["errors"]) for l in open(os.path.join(d, "turns.jsonl"))) if os.path.exists(os.path.join(d, "turns.jsonl")) else None
    return turns, drv, errs


def tps(turns):
    pt = {k: (1 + sum(e["emitted"] for e in st)) / len(st) for k, st in turns.items()}
    V = sum(len(st) for st in turns.values())
    C = sum(1 + sum(e["emitted"] for e in st) for st in turns.values())
    return pt, sum(pt.values()) / max(1, len(pt)), C / max(1, V), V


SEQ = {}


def seq_of(records, key):
    if key not in SEQ:
        conv, turn = key.split("_")
        with safe_open(os.path.join(records, conv, turn, "record.safetensors"), framework="np") as f:
            SEQ[key] = np.concatenate([f.get_tensor("prompt_ids"), f.get_tensor("output_ids")]).astype(np.int64)
    return SEQ[key]


def check_kernel(turns, records, with_extfb=False):
    n = bad_tok = bad_match = supplied = 0
    agree_extfb = comparable = 0
    first_bad = None
    for key, st in turns.items():
        seq = seq_of(records, key)
        idx = R.Index(R.LOOKUP_NS) if with_extfb else None
        for e in sorted(st, key=lambda e: e["pos"]):
            if e["nd"] <= 7:
                continue
            P = e["pos"]
            block = [e["bonus"]] + e["draft"]
            ref_best, ref_out = kernel_ref(seq[:P], block[:NUM_GIVEN] + [-7] * (len(block) - NUM_GIVEN))
            n += 1
            supplied += ref_best >= 0
            tok_ok = (ref_out[NUM_GIVEN:] == block[NUM_GIVEN:]) if ref_best >= 0 else True
            m_ok = e.get("kmatch") == ref_best
            bad_tok += not tok_ok
            bad_match += not m_ok
            if (not tok_ok or not m_ok) and first_bad is None:
                first_bad = dict(turn=key, step=e["step"], pos=P, block=block, kernel_match=e.get("kmatch"),
                                 ref_match=ref_best, ref_ext=ref_out[NUM_GIVEN:])
            if with_extfb:
                while len(idx.seq) < P + 1:
                    idx.append(int(seq[len(idx.seq)]))
                k = e["nd"] - 7
                nf, cont = R.with_appended(idx, e["draft"][:7], lambda: R.lookup_fallback(idx, 3, k, None))
                if ref_best >= 0 or nf:
                    comparable += 1
                    ext_fb = [cont[i] if i < len(cont) else None for i in range(k)]
                    agree_extfb += all(a is None or a == b for a, b in zip(ext_fb, block[NUM_GIVEN:])) and (ref_best >= 0) == bool(nf)
    return dict(steps=n, supplied=supplied, bad_tokens=bad_tok, bad_match=bad_match, first_bad=first_bad,
                agree_extfb=agree_extfb, comparable=comparable)


def first7_split(turns):
    s = {True: [0, 0], False: [0, 0]}
    for st in turns.values():
        for e in st:
            k = R.lead(e["draft"][:7], e["true"][:7]) == 7
            s[k][0] += 1
            s[k][1] += e["emitted"]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/nvme/replay")
    ap.add_argument("--records", default="/nvme/records/night1")
    args = ap.parse_args()
    root = args.root
    print(" N | wt-lookup: exact srv_ct err graph | tok/step mean pooled steps | extfb:3 mean pooled steps | flag-only model mean pooled steps | "
          "kernel matched | verified 8..N-1 == reference (match word ==) ")
    for N in (8, 12, 14, 16):
        d = os.path.join(root, f"wt{N}", "model__none__r0")
        if not os.path.isdir(d):
            continue
        turns, drv, errs = load(d)
        pt, m, pooled, V = tps(turns)
        graph = sum(bool(e.get("draft_graph")) for st in turns.values() for e in st)
        line = (f"{N:2d} | {sum(x['exact'] for x in drv.values())}/{len(drv)} "
                f"{sum(drv[k]['spec_verify_ct'] == len(turns[k]) for k in turns)}/{len(turns)} {errs} {graph}/{V} | "
                f"{m:.3f} {pooled:.3f} {V}")
        fbd = os.path.join(root, f"fb{N}", "extfb-3__none__r0")
        if os.path.isdir(fbd):
            _, fm, fp, fV = tps(load(fbd)[0])
            line += f" | {fm:.3f} {fp:.3f} {fV}"
        else:
            line += " | -"
        _, bm, bp, bV = tps(load(os.path.join(root, f"blk{N}", "model__none__r0"))[0])
        line += f" | {bm:.3f} {bp:.3f} {bV}"
        if N > 8:
            c = check_kernel(turns, args.records, with_extfb=True)
            line += (f" | {c['supplied']}/{c['steps']} ({c['supplied'] / c['steps']:.1%}) | tokens bad {c['bad_tokens']}, "
                     f"match word bad {c['bad_match']} | same proposal as extfb:3 semantics on {c['agree_extfb']}/{c['comparable']} steps where either proposes")
            if c["first_bad"]:
                line += f"\n     first deviation: {c['first_bad']}"
        else:
            ref = load(os.path.join(root, "blk8", "model__none__r0"))[0]
            same = sum(a["pos"] == b["pos"] and a["draft"] == b["draft"] and a["accepted"] == b["accepted"]
                       for k in turns for a, b in zip(turns[k], ref[k]))
            nsteps = sum(len(v) for v in ref.values())
            line += f" | vs stock N=8 run: {same}/{nsteps} steps identical (pos, drafts, accepted), step counts equal on " \
                    f"{sum(len(turns[k]) == len(ref[k]) for k in turns)}/66 turns; kmatch logged on {sum('kmatch' in e for st in turns.values() for e in st)} steps"
        print(line)
        if N == 16:
            ref = load(os.path.join(root, "blk16", "model__none__r0"))[0]
            common = differ = 0
            for k, st in turns.items():
                rp = {e["pos"]: e["draft"] for e in ref[k]}
                for e in st:
                    if e["pos"] in rp:
                        common += 1
                        differ += e["draft"][7:] != rp[e["pos"]][7:]
            s = first7_split(turns)
            print(f"     N=16: block positions 8..15 differ from the stock drafter-only run at the same step position on "
                  f"{differ}/{common} common steps ({differ / max(1, common):.1%}); first 7 drafts all accepted: "
                  f"{s[True][1] / max(1, s[True][0]):.2f} tok/step ({s[True][0]} steps), not: {s[False][1] / max(1, s[False][0]):.2f} ({s[False][0]} steps)")
            for rep in ("c4", "c8", "c8b"):
                cd = os.path.join(root, "wt16", f"model__none__r{rep}")
                if not os.path.isdir(cd):
                    continue
                ct, cdrv, cerr = load(cd)
                c = check_kernel(ct, args.records)
                same_turns = sum(len(ct[k]) == len(turns[k]) and all(
                    (a["pos"], a["draft"], a["accepted"]) == (b["pos"], b["draft"], b["accepted"]) for a, b in zip(ct[k], turns[k])) for k in ct)
                dsteps = sum((a["pos"], a["draft"], a["accepted"]) != (b["pos"], b["draft"], b["accepted"]) for k in ct for a, b in zip(ct[k], turns[k]))
                first = None
                for k in ct:
                    for a, b in zip(ct[k], turns[k]):
                        if (a["pos"], a["draft"]) != (b["pos"], b["draft"]):
                            first = dict(turn=k, step=a["step"], pos=(a["pos"], b["pos"]),
                                         diff_positions=[i + 1 for i, (x, y) in enumerate(zip(a["draft"], b["draft"])) if x != y],
                                         concurrent=a["draft"], solo=b["draft"])
                            break
                    if first:
                        break
                print(f"     concurrent {rep}: {len(ct)} turns, exact {sum(x['exact'] for x in cdrv.values())}/{len(cdrv)}, "
                      f"srv_ct {sum(cdrv[k]['spec_verify_ct'] == len(ct[k]) for k in ct)}/{len(ct)}, shim errors {cerr}, "
                      f"turns identical to solo {same_turns}/{len(ct)} (steps differing {dsteps}); kernel vs own-token reference: "
                      f"tokens bad {c['bad_tokens']}, match word bad {c['bad_match']} of {c['steps']} steps"
                      + (f"\n       first difference vs solo: {first}" if first else "")
                      + (f"\n       first reference deviation: {c['first_bad']}" if c["first_bad"] else ""))


if __name__ == "__main__":
    main()
