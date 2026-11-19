#!/usr/bin/env python3
"""b127 live_check3 (CPU): does a tree's live lookup kernel implement the U8 occurrence-consensus rule?
= research/b118/live_check2.py extended to FORK_AGREE / FORK_SPLIT (union when the tree has neither).

    cd /home/ubuntu/okc-work/serving && python3 research/b127/consensus-ref/live_check3.py TAG --tree TREE
        [--agree X --split Y]   (override the tree's constants: a negative control or the identity check)
        [--consts FILE]         (instead of --tree: a constants file as live_ab2.sh / live_ab3.sh write it)

Reads the live dumps /opt/dlami/nvme/okc/b115/live-TAG-L{0,1,1bias,1stop,0chat,1chat}/model__none__r0 written by
research/b118/live_ab2.sh or research/b127/consensus-ref/live_ab3.sh (same runs; ab3 also records FORK_AGREE /
FORK_SPLIT). Constants: W, N_MIN, CONF_MAX, CONF_SLOTS, FORK_MIN, FORK_MAX and, if present, FORK_AGREE, FORK_SPLIT
(module constants of python/sglang/kernels/ops/speculative/dflash.py). Absent FORK_AGREE / FORK_SPLIT = FORK_MAX:
the rule is then exactly the q26 union and this script gives live_check2's verdict.
Checks (as live_check2):
  1. outputs exact in both runs (driver.jsonl, against the records);
  2. step by step on the LIVE lattices: L0 proposals == the greedy walk; L1 proposals == chain where the U8 rule
     substitutes, else the walk (reference: research/b127/consensus-ref/consensus.py lookup() + rule_use());
     per class (second occurrence agrees past the fork / splits at or before it / none) counts of live and rule
     substitutions;
  3. verify counts per turn / stretch: L0 == offline walk, L1 == offline U8-rule prediction from the dense dumps.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b115")
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b118")
from analyze import greedy_idx, tokens_of  # noqa: E402
from chooser_grid import seq_fresh  # noqa: E402
from fresh_report import read_ids  # noqa: E402
from lookup_analyze import read_prompt_ids  # noqa: E402
import consensus as C  # noqa: E402

ROOT = "/opt/dlami/nvme/okc/b115"
FRESH = "/opt/dlami/nvme/okc/records/fresh1"
NAMES = ("W", "N_MIN", "CONF_MAX", "CONF_SLOTS", "FORK_MIN", "FORK_MAX", "FORK_AGREE", "FORK_SPLIT")


def parse_consts(txt):
    d = {}
    for k, v in re.findall(r"(?m)^\s*(" + "|".join(NAMES) + r")\s*=\s*([0-9][0-9.eE+-]*)", txt):
        d.setdefault(k, v)
    if len(d) < 4:  # one-line form written by live_ab2.sh: "W = 131072 N_MIN = 12 ..."
        d = dict(re.findall(r"(\w+) = ([0-9][0-9.eE+-]*)", txt))
    return d


def tree_consts(tree):
    py = os.path.join(tree, "python") if os.path.isdir(os.path.join(tree, "python", "sglang")) else tree
    path = os.path.join(py, "sglang", "kernels", "ops", "speculative", "dflash.py")
    txt = open(path).read()
    d = parse_consts(txt)
    notes = [f"constants from {path}"]
    wk = os.path.join(py, "sglang", "srt", "speculative", "dflash_worker_v2.py")
    if os.path.exists(wk):
        w = open(wk).read()
        for k in ("fork_agree=", "fork_split=", "fork_max=", "fork_min="):
            if k in w:
                notes.append(f"WARNING: the worker passes {k} explicitly: module constants may not be what runs")
    return d, notes


def walk_probs(scores):
    """[n, 7]: T=1 softmax probability of the greedy walk's pick at each slot, along the walk's own path (FP64)."""
    n = scores.shape[0]
    ar = np.arange(n)
    prev = np.zeros(n, dtype=np.int64)
    out = np.zeros((n, scores.shape[1]))
    for j in range(scores.shape[1]):
        z = scores[ar, j, prev, :].astype(np.float64)
        z -= z.max(-1, keepdims=True)
        e = np.exp(z)
        pr_ = e / e.sum(-1, keepdims=True)
        pick = pr_.argmax(-1)
        out[:, j] = pr_[ar, pick]
        prev = pick
    return out


def seq_of(name):
    """(kind, seq, P0) for an npz name: fresh1__t00204_004 or place1__t00015_000@S+L."""
    if "@" in name:
        rec = name.split("_000@")[0].replace("__", "/")
        return "prompt", read_prompt_ids(rec), int(name.split("@")[1].split("+")[0])
    conv_part, turn = name.rsplit("_", 1)
    conv = conv_part.split("__", 1)[1]
    r = read_ids(os.path.join(FRESH, conv, turn, "record.safetensors"))
    return "fresh", np.concatenate([r["prompt_ids"], r["output_ids"]]), len(r["prompt_ids"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--tree", default="")
    ap.add_argument("--consts", default="")
    ap.add_argument("--agree", type=float, default=None)
    ap.add_argument("--split", type=float, default=None)
    ap.add_argument("--root", default=ROOT)
    args = ap.parse_args()
    notes = []
    if args.tree:
        d, notes = tree_consts(args.tree)
    else:
        path = args.consts or f"/home/ubuntu/okc-work/serving/research/b115/live-{args.tag}.consts"
        d = parse_consts(open(path).read())
        notes = [f"constants from {path}"]
    W, N, TAU, K = int(d["W"]), int(d["N_MIN"]), float(d["CONF_MAX"]), int(d["CONF_SLOTS"])
    FMIN, FMAX = int(d.get("FORK_MIN", 0)), float(d.get("FORK_MAX", 0.0))
    FA = float(d["FORK_AGREE"]) if "FORK_AGREE" in d else FMAX
    FS = float(d["FORK_SPLIT"]) if "FORK_SPLIT" in d else FMAX
    mode = "consensus" if not (FA == FS == FMAX) else "union (FORK_AGREE = FORK_SPLIT = FORK_MAX or absent)"
    if args.agree is not None or args.split is not None:
        FA = args.agree if args.agree is not None else FA
        FS = args.split if args.split is not None else FS
        mode = f"OVERRIDE agree {FA} split {FS} (" + ("consensus" if not (FA == FS == FMAX) else "= union") + ")"
        notes.append("constants overridden on the command line")

    def rule(feat):
        return C.rule_use(feat, fork_agree=FA, fork_split=FS, fork_limit=FMAX, fork_match=FMIN, n_min=N,
                          conf_max=TAU, conf_slots=K, fork_on=FMAX > 0 or FA > 0 or FS > 0)

    lines = []
    pr = lines.append
    res = {}
    for v in (0, 1, "1bias", "1stop", "0chat", "1chat"):
        d_ = os.path.join(args.root, f"live-{args.tag}-L{v}", "model__none__r0")
        if not os.path.isdir(d_):
            continue
        exact = [json.loads(l) for l in open(os.path.join(d_, "driver.jsonl"))] if os.path.exists(os.path.join(d_, "driver.jsonl")) else []
        turns = {}
        if os.path.exists(os.path.join(d_, "turns.jsonl")):
            for l in open(os.path.join(d_, "turns.jsonl")):
                e = json.loads(l)
                turns[(e["conv"], e["turn"])] = e
        steps_ok = steps = subs_live = subs_rule = would = 0
        cls_tab = {c: [0, 0, 0] for c in ("agree", "split", "none")}  # steps, live subs, rule subs (L1 only)
        bad = []
        for f in sorted(glob.glob(os.path.join(d_, "*.npz"))):
            name = os.path.basename(f)[:-4]
            kind, seq, P0 = seq_of(name)
            z = np.load(f)
            o = np.argsort(z["pos"])
            pos = z["pos"][o]
            assert int(pos.max()) + 1 <= W, "window shorter than the prefix: the reference would need the kernel window"
            cand, scores, prop = z["cand"][o].astype(np.int64), z["scores"][o], z["drafts"][o]
            walk = tokens_of(cand, greedy_idx(scores))
            L = C.lookup(seq, pos)
            ch = L["chain"]
            feat = dict(m=L["m"], pw=walk_probs(scores), has2=L["has2"], g=L["g"],
                        agree=np.cumprod((ch == walk).astype(np.int64), axis=1).sum(1))
            full = rule(feat)
            on = v in (1, "1chat")
            use = full if on else np.zeros(len(pos), bool)  # L0 and the vetoes: walk
            expect = np.where(use[:, None], ch, walk)
            ok = (expect == prop).all(1)
            steps += len(pos)
            steps_ok += int(ok.sum())
            live_sub = (prop != walk).any(1)
            subs_live += int(live_sub.sum())
            subs_rule += int((use & (ch != walk).any(1)).sum())
            would += int((full & (ch != walk).any(1)).sum())
            cls = np.where(feat["has2"] & (feat["g"] > feat["agree"]), "agree", np.where(feat["has2"], "split", "none"))
            if v == 1:
                live3 = (feat["m"] >= 3) & (feat["agree"] < 7)
                for c in cls_tab:
                    s_ = live3 & (cls == c)
                    cls_tab[c][0] += int(s_.sum())
                    cls_tab[c][1] += int((s_ & live_sub).sum())
                    cls_tab[c][2] += int((s_ & use & (ch != walk).any(1)).sum())
            for k in np.nonzero(~ok)[0][:5]:
                bad.append(f"{name} pos {int(pos[k])}: m {int(feat['m'][k])} a {int(feat['agree'][k])} class {cls[k]} "
                           f"g {int(feat['g'][k])} p_fork {C.window_conf(feat['pw'][k:k + 1], feat['agree'][k:k + 1], 1)[0]:.6f} "
                           f"conf {float(np.prod(feat['pw'][k, :K])):.4f} rule_sub {bool(use[k])} live_sub {bool(live_sub[k])} "
                           f"live {prop[k].tolist()} chain {ch[k].tolist()} walk {walk[k].tolist()}")
        res[v] = dict(exact=sum(e["exact"] for e in exact), n=len(exact), steps=steps, steps_ok=steps_ok,
                      subs_live=subs_live, subs_rule=subs_rule, would=would, bad=bad, turns=turns, cls=cls_tab)
    if 0 not in res or 1 not in res:
        print(f"no live dumps for tag {args.tag} under {args.root} (need live-{args.tag}-L0 and -L1)")
        sys.exit(2)
    pr(f"outputs exact: L0 {res[0]['exact']}/{res[0]['n']}, L1 {res[1]['exact']}/{res[1]['n']} | constants W {W} N_MIN {N} "
       f"CONF_MAX {TAU} CONF_SLOTS {K} FORK_MIN {FMIN} FORK_MAX {FMAX} FORK_AGREE {FA} FORK_SPLIT {FS} | rule: {mode}")
    for nt in notes:
        pr(f"  ({nt})")
    for v in ("0chat", "1chat"):
        if v in res:
            rb = res[v]
            d_ = os.path.join(args.root, f"live-{args.tag}-L{v}", "model__none__r0")
            chat = [json.loads(l) for l in open(os.path.join(d_, "chat.jsonl"))] if os.path.exists(os.path.join(d_, "chat.jsonl")) else []
            rr = sorted({str(e.get("require_reasoning")) for e in rb["turns"].values()})
            pr(f"chat route L{v[0]} (/v1/chat/completions + input_ids): replies exact {sum(bool(e.get('exact')) for e in chat)}/{len(chat)}; "
               f"require_reasoning seen by the scheduler {rr}; proposal == {'rule' if v == '1chat' else 'walk'} at "
               f"{rb['steps_ok']}/{rb['steps']} steps, live substituted {rb['subs_live']} (rule substitutes {rb['subs_rule']}, "
               f"rule would {rb['would']}); verify steps {[e['verify_steps'] for k, e in sorted(rb['turns'].items())]}")
            for e in chat:
                pr(f"    {e['turn']}: usage {e.get('usage')} finish {e.get('finish_reason')} exact {e.get('exact')}")
    if "1stop" in res:
        rb = res["1stop"]
        pr(f"stop-string veto (lookup on, stop [zzzz-never-occurs]): outputs exact {rb['exact']}/{rb['n']}; proposal == walk at "
           f"{rb['steps_ok']}/{rb['steps']} steps, substituted {rb['subs_live']} (without the veto the rule would "
           f"substitute {rb['would']} of these steps)")
    if "1bias" in res:
        rb = res["1bias"]
        pr(f"logit-bias veto (lookup on, logit_bias {{5: 0.0}}): outputs exact {rb['exact']}/{rb['n']}; proposal == walk at "
           f"{rb['steps_ok']}/{rb['steps']} steps, substituted {rb['subs_live']} (without the veto the rule would "
           f"substitute {rb['would']} of these steps)")
    pr(f"step by step on live lattices: L0 proposal == walk at {res[0]['steps_ok']}/{res[0]['steps']} steps "
       f"(substituted {res[0]['subs_live']}); L1 proposal == rule at {res[1]['steps_ok']}/{res[1]['steps']} steps "
       f"(live substituted {res[1]['subs_live']}, rule substitutes {res[1]['subs_rule']})")
    ct = res[1]["cls"]
    pr("  L1 steps with a match (m >= 3) and a fork (a < 7), by second occurrence: " + "; ".join(
        f"{c}: {ct[c][0]} steps, live substituted {ct[c][1]}, rule substitutes {ct[c][2]}" for c in ct))
    # verify counts against the offline predictions from the dense dumps (consensus.py features)
    Pl, Fl = C.load_cached()
    P = {r["name"]: r for r in Pl}
    F = {r["name"]: r for r in Fl}
    cmp = {0: [0, 0], 1: [0, 0]}
    rows = []
    for v in (0, 1):
        for (conv, turn), e in sorted(res[v]["turns"].items()):
            if "@" in turn:
                key = conv.replace("/", "__") + "_" + turn
                r = P.get(key)
                n_out = int(turn.split("+")[1])
            else:
                key = conv.split("/", 1)[1] + "/" + turn
                r = F.get(key)
                n_out = 220
            if r is None:
                continue
            use = rule(r) if v == 1 else np.zeros(len(r["walk"]), bool)
            acc = np.where(use, r["chain"], r["walk"])
            pred = seq_fresh(acc, n_out)[0]
            live = int(e["verify_steps"])
            cmp[v][0] += pred == live
            cmp[v][1] += 1
            if "@" not in turn:
                rows.append(f"  L{v} {key}: live verify steps {live}, offline {pred}")
    pr(f"verify counts == offline prediction from the dense dumps: L0 {cmp[0][0]}/{cmp[0][1]}, L1 {cmp[1][0]}/{cmp[1][1]}")
    for v in (0, 1):
        tot_live = sum(int(e["verify_steps"]) for e in res[v]["turns"].values())
        pr(f"  L{v} total verify steps {tot_live} over {len(res[v]['turns'])} turns/stretches")
    lines.extend(rows)
    for v in [x for x in (0, 1, "1bias", "1stop", "0chat", "1chat") if x in res]:
        if res[v]["bad"]:
            pr(f"first step mismatches L{v}:")
            lines.extend("  " + b for b in res[v]["bad"][:20])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
