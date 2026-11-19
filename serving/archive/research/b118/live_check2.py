#!/usr/bin/env python3
"""b115 job L check (CPU): does the candidate tree's live lookup kernel implement the rule chooser_grid.py scored?

    python3 research/b115/live_check.py TAG

Reads /opt/dlami/nvme/okc/b115/live-TAG-L{0,1}/model__none__r0 (research/b115/live_ab.sh) and the constants the tree
declared (research/b115/live-TAG.consts). Checks:
  1. outputs exact in both runs (driver.jsonl, against the records);
  2. step by step on the LIVE lattices: L0 proposals == the greedy walk; L1 proposals == chain if (m >= N_MIN and
     conf_CONF_SLOTS < CONF_MAX) else walk (chain / m as chooser_grid.chains, conf as chooser_grid.walk_conf);
  3. verify counts per turn / stretch (turns.jsonl): L0 == offline walk prediction, L1 == offline rule prediction
     from the dense dumps (main/dense, freshF1/dense; n_out = 220 for fresh replies, 1600 for prompt slices).
"""
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b115")
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b118")
from analyze import greedy_idx, tokens_of  # noqa: E402
from chooser_grid import build_fresh, build_prompt, chains, seq_fresh, walk_conf  # noqa: E402
from fresh_report import read_ids  # noqa: E402
from lookup_analyze import read_prompt_ids  # noqa: E402

ROOT = "/opt/dlami/nvme/okc/b115"
FRESH = "/opt/dlami/nvme/okc/records/fresh1"


def consts(tag):
    txt = open(f"/home/ubuntu/okc-work/serving/research/b115/live-{tag}.consts").read()
    d = dict(re.findall(r"(\w+) = ([0-9.]+)", txt))
    global FORK_MIN, FORK_MAX
    FORK_MIN, FORK_MAX = int(d.get("FORK_MIN", 0)), float(d.get("FORK_MAX", 0.0))
    return int(d["W"]), int(d["N_MIN"]), float(d["CONF_MAX"]), int(d["CONF_SLOTS"])


FORK_MIN, FORK_MAX = 0, 0.0


def walk_probs(scores):
    """[n, 7]: T=1 softmax probability of the greedy walk's pick at each slot, along the walk's own path."""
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


def union_rule(m, conf, ch, walk, pw, N, TAU):
    """armed gate OR fork gate (research/b118/div_rule.py: rule_gate() | rule_div(FORK_MIN, 1, FORK_MAX, "eff"))."""
    armed = (m >= N) & (conf < TAU)
    a = np.cumprod((ch == walk).astype(np.int64), axis=1).sum(1)
    pf = pw[np.arange(len(a)), np.minimum(a, pw.shape[1] - 1)]
    fork = (FORK_MAX > 0) & (a < pw.shape[1]) & (m >= 3) & (m + a >= FORK_MIN) & (pf < FORK_MAX)
    return armed | fork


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
    tag = sys.argv[1]
    W, N, TAU, K = consts(tag)
    lines = []
    pr = lines.append
    res = {}
    for v in (0, 1, "1bias", "1stop", "0chat", "1chat"):
        d = os.path.join(ROOT, f"live-{tag}-L{v}", "model__none__r0")
        if not os.path.isdir(d):
            continue
        exact = [json.loads(l) for l in open(os.path.join(d, "driver.jsonl"))] if os.path.exists(os.path.join(d, "driver.jsonl")) else []
        turns = {}
        if os.path.exists(os.path.join(d, "turns.jsonl")):
            for l in open(os.path.join(d, "turns.jsonl")):
                e = json.loads(l)
                turns[(e["conv"], e["turn"])] = e
        steps_ok = steps = subs_live = subs_rule = would = 0
        bad = []
        for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
            name = os.path.basename(f)[:-4]
            kind, seq, P0 = seq_of(name)
            z = np.load(f)
            o = np.argsort(z["pos"])
            pos = z["pos"][o]
            assert int(pos.max()) + 1 <= W, "window shorter than the prefix: chains() would need the kernel window"
            cand, scores, prop = z["cand"][o].astype(np.int64), z["scores"][o], z["drafts"][o]
            walk = tokens_of(cand, greedy_idx(scores))
            conf = walk_conf(scores)[:, K - 1]
            m, ch, _ = chains(seq, pos)
            full = union_rule(m, conf, ch, walk, walk_probs(scores), N, TAU)
            rule = full if v in (1, "1chat") else np.zeros(len(pos), bool)  # L0 and the vetoes: walk
            expect = np.where(rule[:, None], ch, walk)
            ok = (expect == prop).all(1)
            steps += len(pos)
            steps_ok += int(ok.sum())
            subs_live += int((prop != walk).any(1).sum())
            subs_rule += int((rule & (ch != walk).any(1)).sum())
            would += int((full & (ch != walk).any(1)).sum())
            for k in np.nonzero(~ok)[0][:5]:
                bad.append(f"{name} pos {int(pos[k])}: m {int(m[k])} conf {conf[k]:.4f} rule_sub {bool(rule[k])} "
                           f"live_sub {bool((prop[k] != walk[k]).any())} live {prop[k].tolist()} chain {ch[k].tolist()} walk {walk[k].tolist()}")
        res[v] = dict(exact=sum(e["exact"] for e in exact), n=len(exact), steps=steps, steps_ok=steps_ok,
                      subs_live=subs_live, subs_rule=subs_rule, would=would, bad=bad, turns=turns)
    pr(f"outputs exact: L0 {res[0]['exact']}/{res[0]['n']}, L1 {res[1]['exact']}/{res[1]['n']} | constants W {W} N_MIN {N} "
       f"CONF_MAX {TAU} CONF_SLOTS {K} FORK_MIN {FORK_MIN} FORK_MAX {FORK_MAX}")
    for v in ("0chat", "1chat"):
        if v in res:
            rb = res[v]
            d = os.path.join(ROOT, f"live-{tag}-L{v}", "model__none__r0")
            chat = [json.loads(l) for l in open(os.path.join(d, "chat.jsonl"))] if os.path.exists(os.path.join(d, "chat.jsonl")) else []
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
    # verify counts against the offline predictions from the dense dumps
    import div_rule as DR
    Pl, Fl, _ = DR.build()
    P = {r["name"]: r for r in Pl}
    F = {r["name"]: r for r in Fl}
    offline = DR.rule_gate(N, TAU, K)
    if FORK_MAX > 0:
        offline = (lambda g, f: (lambda r: g(r) | f(r)))(DR.rule_gate(N, TAU, K), DR.rule_div(FORK_MIN, 1, FORK_MAX, "eff"))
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
            use = offline(r) if v == 1 else np.zeros(len(r["walk"]), bool)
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
