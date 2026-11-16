"""Read tonight's (Nov 17) judge results and turn them into the Nov 18 settings. Reads files only.

    python3 research/b75/read_nov17.py                      # the night's saved judge outputs in rig/logs
    python3 research/b75/read_nov17.py --jobs b1e617ef e4fc66f2 --scored 724b81b5   # explicit judge JSON ids (test)

Prints, per run: (a) the result against the logged predictions (RESEARCH_LOG.md, "Nov 16 09:55 - PREDICTIONS"),
(b) the memory terms of research/b74/mem (pool, weight, over stock against S2 b1e617ef: 3,497,102 tokens,
71.145 GB, -10.4 GB), (c) the Nov 18 mem-fraction by the rule of research/b75/nov18_tree.md row (i) (and row (ii)
when a lending-off run is present), (d) the frontier-model score with tonight's rungs in place of the board run's
(rig/analysis/score_predict.py's model, base = the board run 724b81b5).
"""

import argparse
import importlib.util
import json
import math
import os
import re

SERVING = "/home/ubuntu/okc-work/serving"
LOGS = f"{SERVING}/rig/logs"
BOARD = "724b81b5"  # the Nov 15 scored run of patch-M: the board's 2.2823

# Logged predictions for V9 (RESEARCH_LOG.md, Nov 16 09:55): tok/s/GPU per load, memory, gates, score.
PRED_TPUT = {4: (18950, 19350), 16: (25600, 26400), 32: (30600, 31400)}
PRED_OVER = (-9.5, -8.5)
PRED_POOL = (2.85e6, 3.4e6)
PRED_WEIGHT_ABOVE_S2 = 0.7  # GB of eager modules, plus NCCL's large-message buffers (not predicted)
PRED_AGREEMENT = {"first": (0.94, 0.95), "later": (0.97, 0.97)}
PRED_SCORE = (2.38, 2.42)

# S2 (Nov 16 check b1e617ef, lending on, 0.73): the reference of research/b74/mem.
S2_POOL, S2_WEIGHT, S2_OVER = 3497102, 71.145, -10.4

# Memory model (research/b74/mem/oproj_pairs.py): GiB per KV token per rank, GiB per 1.0 of mem-fraction,
# GiB per replica row, and the replicated o_proj's static cost (full weights 7.75 + point-to-point buffers 1.3-2.6).
KV_BYTES = 4096 + 0.15 * 11776 + 2563
KV_GIB = KV_BYTES / (1 << 30)
STEP_GIB = 140.4
ROW_GIB = 1.698e9 / (1 << 30)
OPROJ_GIB = 7.75 + 1.95
POOL_FLOOR = 2.9e6
OVER_CAP = 1.2
F_KEEP = {4: 0.780, 3: 0.768, 2: 0.755, 1: 0.743}


def load_json(job):
    path = f"{LOGS}/judge-{job[:8]}.json"
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def job_of(out_path):
    try:
        text = open(out_path).read()
    except OSError:
        return None
    m = re.findall(r"job ([0-9a-f]{16}) status", text)
    return m[-1] if m else None


def derived(res):
    out = {}
    for item in (res.get("launch_settings") or {}).get("derived") or []:
        out[item.get("setting")] = item.get("build")
    return out


def pool_of(res):
    d = derived(res)
    pool = d.get("max_total_num_tokens") or d.get("internal_states[0].memory_usage.token_capacity")
    if pool is None:
        m = re.search(r"max_total_num_tokens=(\d+)", (res.get("startup_log") or {}).get("text") or "")
        pool = int(m.group(1)) if m else None
    return pool, d.get("internal_states[0].memory_usage.weight")


def flags_of(d):
    flags = d.get("serving_flags") or (d.get("result") or {}).get("serving_flags") or {}
    return flags


def summarize(job, d):
    res = d.get("result") or {}
    pool, weight = pool_of(res)
    flags = flags_of(d)
    lend = any("lend-experts" in k for k in flags)
    row = {
        "job": job,
        "status": d.get("status"),
        "passed": res.get("passed"),
        "mode": d.get("mode"),
        "over": (res.get("gpu_memory") or {}).get("over_stock_gb"),
        "pool": pool,
        "weight": weight,
        "startup_s": res.get("startup_s"),
        "lend": lend,
        "mem_fraction": flags.get("--mem-fraction-static"),
        "rungs": res.get("rungs") or [],
        "score": (res.get("frontier") or {}).get("score"),
        "agreement": ((res.get("later_turns") or {}).get("first_agreement"),
                      (res.get("later_turns") or {}).get("later_agreement")),
        "kl": ((res.get("correctness") or {}).get("prefill_kl_mean"),
               (res.get("correctness") or {}).get("decode_kl_mean")),
        "reasons": ((res.get("correctness") or {}).get("reasons"), (res.get("later_turns") or {}).get("reasons")),
    }
    return row


def mark(x, lo, hi):
    if x is None:
        return "n/a"
    return "below" if x < lo else ("above" if x > hi else "inside")


def report_a(row):
    print(f"\n== job {row['job']} ({row['mode']}, status {row['status']}, passed {row['passed']}, "
          f"lending {'on' if row['lend'] else 'off'}, mem-fraction {row['mem_fraction']}, startup {row['startup_s']} s)")
    for g in row["rungs"]:
        c = g.get("concurrency")
        t = g.get("tok_s_per_gpu")
        rng = PRED_TPUT.get(c)
        verdict = mark(t, *rng) if rng else "no prediction (1 user)"
        print(f"  c{c}: {t:.0f} tok/s/GPU, {g.get('tok_s_per_user_e2e')} tok/s/user, TTFT first p90 "
              f"{g.get('ttft_first_p90_s')} s, later {g.get('ttft_later_p90_s')} s, acceptance {g.get('acceptance')}, "
              f"cache hit {g.get('cache_hit')} | prediction {rng}: {verdict}")
    print(f"  memory over stock {row['over']} GB (prediction {PRED_OVER}: {mark(row['over'], *PRED_OVER)}); "
          f"pool {row['pool']} (prediction {PRED_POOL[0]:.3g}..{PRED_POOL[1]:.3g}: {mark(row['pool'], *PRED_POOL)}); "
          f"weight {row['weight']} GB")
    fa, la = row["agreement"]
    print(f"  gates: agreement first / later {fa} / {la} (prediction {PRED_AGREEMENT['first']} / "
          f"{PRED_AGREEMENT['later']}); KL prefill / decode {row['kl'][0]} / {row['kl'][1]}; reasons {row['reasons']}")
    if row["score"] is not None:
        print(f"  SCORE {row['score']} (prediction {PRED_SCORE}: {mark(row['score'], *PRED_SCORE)})")


def report_b(row):
    if row["pool"] is None or row["over"] is None:
        print(f"  memory terms: incomplete (pool {row['pool']}, over {row['over']})")
        return
    d_pool = row["pool"] - S2_POOL
    d_kv = -d_pool * KV_GIB  # GiB of static memory taken before KV sizing beyond S2's
    d_over = row["over"] - S2_OVER
    d_w = None if row["weight"] is None else row["weight"] - S2_WEIGHT
    same_f = row["mem_fraction"] in (None, "0.73", 0.73)
    note = "" if same_f else f" (mem-fraction {row['mem_fraction']}, not S2's 0.73: subtract {STEP_GIB:.1f} GiB per 1.0)"
    print(f"  vs S2: pool {d_pool:+,} tokens = {d_kv:+.2f} GiB static before KV sizing (e_b + w + lending delta); "
          f"over stock {d_over:+.2f} GB (e_a - w); weight {d_w if d_w is None else round(d_w, 3)} GB{note}")


def ceil5(f):
    return math.ceil(f * 200 - 1e-9) / 200


def rule_i(pool, over):
    """Nov 18 row (i): X13 with R replica rows + T. Largest R in 4, 3, 2 whose fraction gives pool >= 2.9M with
    predicted over stock <= +1.2 GB; the fraction is at least the one that keeps tonight's pool (F_KEEP)."""
    base_gib = pool * KV_GIB
    for r in (4, 3, 2, 1):
        f_need = 0.73 + (POOL_FLOOR * KV_GIB + r * ROW_GIB - base_gib) / STEP_GIB
        f = ceil5(max(f_need, F_KEEP[r]))
        p = (base_gib + STEP_GIB * (f - 0.73) - r * ROW_GIB) / KV_GIB
        o = over + STEP_GIB * (f - 0.73)
        if o <= OVER_CAP:
            return r, f, p, o
    return None


def rule_ii(pool, over):
    """Row (ii): X13 with the replicated o_proj only (no lending, no replicas) + T, from a lending-off run at 0.73."""
    base_gib = pool * KV_GIB
    f_need = 0.73 + (POOL_FLOOR * KV_GIB + OPROJ_GIB - base_gib) / STEP_GIB
    f = ceil5(max(f_need, 0.73))
    p = (base_gib + STEP_GIB * (f - 0.73) - OPROJ_GIB) / KV_GIB
    o = over + STEP_GIB * (f - 0.73)
    return f, p, o


def at_073(row):
    """Pool (GiB) and over stock (GB) the run would have at mem-fraction 0.73 (the rule's reference)."""
    f = float(row["mem_fraction"] or 0.73)
    return row["pool"] * KV_GIB - STEP_GIB * (f - 0.73), row["over"] - STEP_GIB * (f - 0.73)


def report_c(rows):
    lend_on = [r for r in rows if r["lend"] and r["pool"] and r["over"] is not None]
    lend_off = [r for r in rows if not r["lend"] and r["pool"] and r["over"] is not None]
    print("\n(c) Nov 18 mem-fraction (rule of research/b75/nov18_tree.md; runs normalized to 0.73):")
    if lend_on:
        pool_gib = min(at_073(r)[0] for r in lend_on)
        over = max(at_073(r)[1] for r in lend_on)
        got = rule_i(pool_gib / KV_GIB, over)
        if got:
            r, f, p, o = got
            print(f"  row (i): pool at 0.73 {pool_gib / KV_GIB:,.0f}, over at 0.73 {over:+.1f} -> R = {r}, "
                  f"mem-fraction {f:.3f}: pool about {p / 1e6:.2f}M, over stock about {o:+.1f} GB  "
                  f"[conf: REPLICAS={r} MEMF={f:.3f}]")
        else:
            print(f"  row (i): no R in 4..1 keeps over stock <= +{OVER_CAP} GB with pool >= 2.9M: keep the host tier")
    else:
        print("  row (i): no lending-on run with memory numbers")
    if lend_off:
        pool_gib = min(at_073(r)[0] for r in lend_off)
        over = max(at_073(r)[1] for r in lend_off)
        f, p, o = rule_ii(pool_gib / KV_GIB, over)
        print(f"  row (ii): lending-off pool at 0.73 {pool_gib / KV_GIB:,.0f}, over {over:+.1f} -> o_proj only at "
              f"{f:.3f}: pool about {p / 1e6:.2f}M, over about {o:+.1f} GB [conf: MEMF={f:.3f}]"
              + ("" if o <= OVER_CAP else "  OVER THE +1.2 GB TARGET"))


def score_model():
    spec = importlib.util.spec_from_file_location("score_predict", f"{SERVING}/rig/analysis/score_predict.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.read_curve


def report_d(rows):
    read_curve = score_model()
    base = load_json(BOARD)
    res = base.get("result") or base
    ours = {g["concurrency"]: (g["tok_s_per_user_e2e"], g["tok_s_per_gpu"]) for g in res["rungs"]}
    stock = {p["concurrency"]: (p["tok_s_per_user"], p["stock_tok_s_per_gpu"]) for p in res["frontier"]["points"]}

    def score(points):
        new = {c: read_curve(list(points.values()), stock[c][0]) for c in stock}
        return math.exp(sum(math.log(new[c] / stock[c][1]) for c in stock) / len(stock)), new

    base_model, _ = score(ours)
    bias = res["frontier"]["score"] / base_model
    for label, group in (("lending on", [r for r in rows if r["lend"]]), ("lending off", [r for r in rows if not r["lend"]])):
        passed = [r for r in group if r["passed"]]
        if not passed:
            continue
        scored = [r for r in passed if len(r["rungs"]) > 1]
        replaced = dict(ours)
        used = []
        for r in (scored[-1:] if scored else passed):
            for g in r["rungs"]:
                replaced[g["concurrency"]] = (g["tok_s_per_user_e2e"], g["tok_s_per_gpu"])
                used.append(f"c{g['concurrency']}<-{r['job'][:8]}")
        s, new = score(replaced)
        print(f"\n(d) {label}: frontier model, base = board run {BOARD} (judge {res['frontier']['score']:.4f}, model "
              f"{base_model:.4f}); replaced {', '.join(used)}")
        print("  " + "  ".join(f"c{c} {new[c] / stock[c][1]:.3f}" for c in sorted(stock))
              + f"  -> score {s:.3f} (model), {s * bias:.3f} (bias-corrected); logged prediction {PRED_SCORE}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="auto-nov17")
    ap.add_argument("--jobs", nargs="*", default=None, help="judge job ids (8+ hex) instead of the saved outputs")
    ap.add_argument("--scored", default=None, help="a scored run's job id (with --jobs)")
    args = ap.parse_args()
    jobs = []
    if args.jobs is not None:
        jobs = list(args.jobs) + ([args.scored] if args.scored else [])
    else:
        for name in ("check1", "check2", "check3", "scored"):
            j = job_of(f"{LOGS}/{args.prefix}.{name}.out")
            if j:
                jobs.append(j)
            else:
                print(f"{args.prefix}.{name}: no job yet")
    rows = []
    for j in jobs:
        d = load_json(j)
        if d is None:
            print(f"job {j}: no saved JSON in {LOGS}")
            continue
        row = summarize(j, d)
        rows.append(row)
        report_a(row)
        report_b(row)
    if rows:
        report_c(rows)
        report_d(rows)


if __name__ == "__main__":
    main()
