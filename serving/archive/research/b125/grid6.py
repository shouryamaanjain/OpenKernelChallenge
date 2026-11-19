#!/usr/bin/env python3
"""b125 grid6 (idea helper round 17, A1): does the fork rule's edge over the armed gate survive longer histories?
The judge's ring holds 74-86K tokens; our replays 18-19K. Limit the match search to the last W tokens and look at
the trend; also chain lead v copy distance at fixed match length. CPU only."""
import glob, os, sys, time
import numpy as np
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b118")
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b115")
from analyze import load as load_prompt_dumps  # noqa
from chooser_grid import lead, seq_fresh, seq_prompt, prev_occurrence, CAP  # noqa
from fresh_report import read_ids  # noqa
from lookup_analyze import read_prompt_ids  # noqa
from div_rule import feats, rule_gate, rule_div, PROMPT, FRESH, RECORDS  # noqa


def chains_w(seq, anchors, prev, W):
    A = len(anchors)
    m = np.zeros(A, dtype=np.int64); ii = np.full(A, -1, dtype=np.int64)
    for n in range(1, CAP + 1):
        p = prev[n][anchors]
        ok = (p >= 0) & (anchors - p <= W)
        m[ok] = n; ii[ok] = p[ok]
    ch = np.full((A, 7), -2, dtype=np.int64)
    for k in range(A):
        if m[k] == 0:
            continue
        a, i, mk = int(anchors[k]), int(ii[k]), int(m[k])
        if not np.array_equal(seq[a - mk + 1: a + 1], seq[i - mk + 1: i + 1]):
            m[k] = 0; continue
        q = a - i
        c = []
        for j in range(7):
            c.append(int(seq[i + 1 + j]) if j < q else c[j - q])
        ch[k] = c
    return m, ch, anchors - ii


t0 = time.time()
RAW = []
for r in load_prompt_dumps(PROMPT):
    rec = r["name"].split("_000@")[0].replace("__", "/")
    ids = read_prompt_ids(rec)
    RAW.append(dict(kind="prompt", group=r["group"], seq=ids, pos=r["pos"], true7=r["true7"], cand=r["cand"].astype(np.int64), scores=r["scores"],
                    drafts=r["drafts"], valid=r["valid"], prev=prev_occurrence(ids)))
for f in sorted(glob.glob(os.path.join(FRESH, "*.npz"))):
    name = os.path.basename(f)[:-4]
    conv_part, turn = name.rsplit("_", 1)
    conv = conv_part.split("__", 1)[1]
    rec = read_ids(os.path.join(RECORDS, conv, turn, "record.safetensors"))
    z = np.load(f)
    seq = np.concatenate([rec["prompt_ids"], rec["output_ids"]])
    o = np.argsort(z["pos"])
    RAW.append(dict(kind="fresh", group="fresh", seq=seq, pos=z["pos"][o], true7=z["true7"][o], cand=z["cand"][o].astype(np.int64), scores=z["scores"][o],
                    drafts=z["drafts"][o], n_out=len(rec["output_ids"]), prev=prev_occurrence(seq)))
print(f"loaded {len(RAW)} records in {time.time()-t0:.0f}s; prompt anchor positions: median {int(np.median(np.concatenate([x['pos'] for x in RAW if x['kind']=='prompt'])))}, "
      f"max {max(int(x['pos'].max()) for x in RAW if x['kind']=='prompt')}; fresh prompt lengths {sorted(set(int(x['pos'].min()) for x in RAW if x['kind']=='fresh'))[:3]}..")
G = rule_gate(); D = rule_div(5, 1, 0.95, "eff")


def score(R, rule):
    sw = tw = sc = tc = 0
    for r in R:
        use = rule(r); acc = np.where(use, r["chain"], r["walk"])
        if r["kind"] == "prompt":
            s0, t0_, _ = seq_prompt(r["walk"], r["valid"]); s1, t1, _ = seq_prompt(acc, r["valid"])
        else:
            s0, t0_, _ = seq_fresh(r["walk"], r["n_out"]); s1, t1, _ = seq_fresh(acc, r["n_out"])
        sw, tw, sc, tc = sw + s0, tw + t0_, sc + s1, tc + t1
    return 100 * ((tc / sc) / (tw / sw) - 1)


print("W (tokens of history searched) | agentic: armed / union / union - armed | fresh: armed / union / union - armed | share of agentic anchors with m>=3, m>=12")
keep = {}
for W in (1000, 2000, 4000, 8000, 16000, 10**9):
    R = []
    for x in RAW:
        m, ch, dist = chains_w(x["seq"], x["pos"], x["prev"], W)
        pw, pcd, agree, _ = feats(x["cand"], x["scores"], x["drafts"], ch)
        d = dict(kind=x["kind"], group=x["group"], walk=lead(x["drafts"], x["true7"]), chain=lead(ch, x["true7"]), m=m, pw=pw, agree=agree, dist=dist)
        if x["kind"] == "prompt":
            d["valid"] = x["valid"]
        else:
            d["n_out"] = x["n_out"]
        R.append(d)
    AG = [r for r in R if r["group"] == "agentic"]; F = [r for r in R if r["kind"] == "fresh"]
    U = lambda r: G(r) | D(r)
    ga, ua, gf, uf = score(AG, G), score(AG, U), score(F, G), score(F, U)
    mm = np.concatenate([r["m"] for r in AG])
    print(f"{W if W < 10**9 else 'unlimited':>9} | {ga:+6.2f} / {ua:+6.2f} / {ua-ga:+5.2f} | {gf:+6.2f} / {uf:+6.2f} / {uf-gf:+5.2f} | {100*(mm>=3).mean():.1f}% {100*(mm>=12).mean():.1f}%")
    keep[W] = (AG, F)
AG, F = keep[10**9]
for nm, R in (("agentic", AG), ("fresh", F)):
    m = np.concatenate([r["m"] for r in R]); a = np.concatenate([r["agree"] for r in R]); dist = np.concatenate([r["dist"] for r in R])
    ch = np.concatenate([r["chain"] for r in R]); wk = np.concatenate([r["walk"] for r in R])
    print(f"-- {nm} (unlimited window): chain lead and walk lead by copy distance, anchors with a fork (a < 7)")
    for lo, hi, lab in ((3, 4, "m 3-4"), (5, 11, "m 5-11"), (12, 15, "m 12-15"), (16, 16, "m 16")):
        row = []
        for dl, dh in ((0, 1000), (1000, 4000), (4000, 8000), (8000, 10**9)):
            s = (m >= lo) & (m <= hi) & (a < 7) & (dist > dl) & (dist <= dh)
            row.append(f"{int(s.sum()):>5}: chain {ch[s].mean() if s.any() else float('nan'):.2f} walk {wk[s].mean() if s.any() else float('nan'):.2f}")
        print(f"   {lab:<8} | q<=1K {row[0]} | 1-4K {row[1]} | 4-8K {row[2]} | >8K {row[3]}")
print(f"(total {time.time()-t0:.0f}s)")
