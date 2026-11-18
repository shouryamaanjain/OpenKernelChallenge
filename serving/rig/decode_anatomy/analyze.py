#!/usr/bin/env python3
"""Per-layer anatomy of DFlash decode steps from an nsys sqlite export (--cuda-graph-trace=node).

    python3 analyze.py DB.sqlite [--bs-graph GRAPHID] [--dump-step K] [--skip-first 3] [--json out.json]

A decode step = draft graph replay -> (eager) -> target-verify graph replay -> (eager tail) until the next
draft replay. The target graph is the graph whose kernels include the attention anchor; the draft graph is
the last other graph replay before it. Graph-internal kernels are grouped by the correlationId of their
cudaGraphLaunch. Layers inside the target graph are split at the attention anchor: a layer runs from the
first op after the previous layer's second norm-residual boundary kernel to its own second boundary kernel.

gap  = start - end of the previous op in start order (negative: overlap, e.g. PDL or a side stream)
idle = start - max(end of all earlier ops) clipped at 0 (time the GPU ran nothing)
"""
import argparse
import collections
import json
import re
import sqlite3
import statistics

ATTN_ANCHORS = ("attn8_kernel", "attn8w_kernel", "lean8s_kernel", "verify_attention", "FlashAttnFwdSm90")
SMALL = 5.0  # us: a "small" kernel for chain detection
BOUNDARY = ("norm_residual",)


def short(name, n=90):
    name = name.replace("(anonymous namespace)", "anon").replace("<unnamed>", "anon")
    if name.startswith("void "):
        name = name[5:]
    # strip template args (innermost first), then the parameter list
    prev = None
    while prev != name:
        prev = name
        name = re.sub(r"<[^<>]*>", "", name)
    name = re.sub(r"\(.*", "", name)
    return name.strip()[-n:]


def load(path):
    db = sqlite3.connect(path)
    S = dict(db.execute("select id, value from StringIds"))
    rt = dict((c, S[n]) for c, n in db.execute("select correlationId, nameId from CUPTI_ACTIVITY_KIND_RUNTIME"))
    ops = []
    for st, en, sid, corr, gid, nid, dn, gx, gy, gz, bx in db.execute(
        "select start, end, streamId, correlationId, graphId, graphNodeId, demangledName, gridX, gridY, gridZ, blockX "
        "from CUPTI_ACTIVITY_KIND_KERNEL"
    ):
        ops.append(dict(s=st, e=en, st=sid, c=corr, g=gid, n=S[dn], grid=(gx, gy, gz), blk=bx, k="K"))
    for tbl, label in (("CUPTI_ACTIVITY_KIND_MEMSET", "memset"), ("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy")):
        try:
            cols = [r[1] for r in db.execute(f"PRAGMA table_info({tbl})")]
            extra = ", copyKind" if "copyKind" in cols else ", 0"
            gcol = ", graphId" if "graphId" in cols else ", NULL"
            for st, en, sid, corr, nb, ck, gid in db.execute(
                f"select start, end, streamId, correlationId, bytes{extra}{gcol} from {tbl}"
            ):
                kind = {1: "HtoD", 2: "DtoH", 8: "DtoD", 10: "PtoP"}.get(ck, str(ck)) if label == "memcpy" else ""
                ops.append(dict(s=st, e=en, st=sid, c=corr, g=gid, n=f"[{label} {kind} {nb}B]".replace("  ", " "),
                                grid=(0, 0, 0), blk=0, k="M"))
        except sqlite3.OperationalError:
            pass
    ops.sort(key=lambda o: (o["s"], o["e"]))
    for o in ops:
        api = rt.get(o["c"], "")
        o["api"] = api
        o["graph"] = api.startswith("cudaGraphLaunch")
    return ops


def group_graphs(ops):
    by = collections.OrderedDict()
    for o in ops:
        if o["graph"]:
            by.setdefault(o["c"], []).append(o)
    gl = []
    for c, lst in by.items():
        lst.sort(key=lambda o: (o["s"], o["e"]))
        gid = collections.Counter(o["g"] for o in lst).most_common(1)[0][0]
        gl.append(dict(c=c, ops=lst, s=lst[0]["s"], e=max(o["e"] for o in lst), gid=gid,
                       attn=sum(any(a in o["n"] for a in ATTN_ANCHORS) for o in lst)))
    gl.sort(key=lambda g: g["s"])
    return gl


def annotate(seq):
    """gap and idle for an ordered op list (in place: returns list of dicts with gap/idle)."""
    out = []
    pe = None
    me = None
    last_on = {}
    for o in seq:
        gap = 0.0 if pe is None else (o["s"] - pe) / 1e3
        idle = 0.0 if me is None else max(0.0, (o["s"] - me) / 1e3)
        sgap = (o["s"] - last_on[o["st"]]) / 1e3 if o["st"] in last_on else gap
        out.append(dict(o, d=(o["e"] - o["s"]) / 1e3, gap=gap, idle=idle, sgap=sgap))
        pe = o["e"]
        me = o["e"] if me is None else max(me, o["e"])
        last_on[o["st"]] = o["e"]
    return out


def split_layers(tops):
    """tops: annotated ops of one target graph. Returns (prologue, [layer ops...], epilogue)."""
    attn = [i for i, o in enumerate(tops) if any(a in o["n"] for a in ATTN_ANCHORS)]
    # FlashAttention prepare/combine kernels are not anchors; keep the main kernel only (first per layer)
    attn = [i for i in attn if "Combine" not in tops[i]["n"]]
    bnd = [i for i, o in enumerate(tops) if any(b in o["n"] for b in BOUNDARY)]
    ends = []
    for a in attn:
        after = [b for b in bnd if b > a]
        ends.append(after[1] if len(after) >= 2 else None)
    # layer k>0 starts after layer k-1's end; layer 0 starts as many ops before its attention as layer 1 does
    starts = [None] * len(attn)
    for k in range(1, len(attn)):
        starts[k] = ends[k - 1] + 1
    # The last layer has no fused FFN boundary (no next pre-attn norm): end it where the previous layer's
    # sequence ends minus that boundary op, so the unfused post-FFN norm / residual go to the epilogue.
    if ends[-1] is None:
        k = len(attn) - 1
        prev_len = ends[k - 1] - starts[k - 1] + 1 if k >= 1 else 1
        ends[-1] = min(len(tops) - 1, starts[k] + prev_len - 2)
    if len(attn) > 1:
        lead = attn[1] - starts[1]
        starts[0] = max(0, attn[0] - lead)
    else:
        starts[0] = 0
    layers = [tops[starts[k]: ends[k] + 1] for k in range(len(attn))]
    return tops[: starts[0]], layers, tops[ends[-1] + 1:]


def summarize(seq):
    return dict(n=len(seq), kern=sum(o["d"] for o in seq), gap=sum(max(0.0, o["gap"]) for o in seq),
                idle=sum(o["idle"] for o in seq),
                wall=((max(o["e"] for o in seq) - seq[0]["s"]) / 1e3) if seq else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--bs-graph", type=int, default=None, help="target graphId to keep (default: most common)")
    ap.add_argument("--dump-step", type=int, default=None, help="print this steady step's full op list")
    ap.add_argument("--skip-first", type=int, default=3, help="steps to skip after any idle period > 20 ms")
    ap.add_argument("--json", default=None)
    ap.add_argument("--list-graphs", action="store_true")
    args = ap.parse_args()

    ops = load(args.db)
    graphs = group_graphs(ops)
    if args.list_graphs:
        c = collections.Counter((g["gid"], len(g["ops"]), g["attn"]) for g in graphs)
        for (gid, n, a), k in sorted(c.items()):
            print(f"graphId {gid}: {k} replays, {n} ops, {a} attention anchors")
        return
    tgt = [g for g in graphs if g["attn"] >= 2]
    tg_ids = collections.Counter(g["gid"] for g in tgt)
    gid = args.bs_graph if args.bs_graph is not None else tg_ids.most_common(1)[0][0]
    print(f"# target graph replays by graphId: {dict(tg_ids)}; using {gid}")

    eager = [o for o in ops if not o["graph"]]
    ei = 0
    steps = []
    gi = 0
    ntg = len(graphs)
    # index graphs by position
    for idx, g in enumerate(graphs):
        if g["attn"] < 2 or g["gid"] != gid:
            continue
        # draft graph: the last non-target graph replay before g, after the previous target replay
        j = idx - 1
        draft = None
        while j >= 0 and graphs[j]["attn"] < 2:
            draft = graphs[j]
            break
        if draft is None:
            continue
        # next draft replay (end of this step's tail)
        nxt = graphs[idx + 1] if idx + 1 < ntg else None
        if nxt is None or nxt["attn"] >= 2:
            continue
        prev_t = graphs[j - 1] if j - 1 >= 0 else None
        steps.append(dict(draft=draft, tgt=g, nxt=nxt, prev=prev_t, idx=idx))

    # steady-state filter: drop the first --skip-first steps after a long idle or a non-step graph replay,
    # and steps whose window contains a prefill graph / large eager work
    keep = []
    run = 0
    last_end = None
    for st in steps:
        period = (st["nxt"]["s"] - st["draft"]["s"]) / 1e3
        st["period"] = period
        contiguous = (st["prev"] is not None and st["prev"]["attn"] >= 2 and st["prev"]["gid"] == gid
                      and last_end is not None and (st["draft"]["s"] - last_end) / 1e3 < 20000)
        run = run + 1 if contiguous else 0
        last_end = st["tgt"]["e"]
        st["run"] = run
        if run >= args.skip_first:
            keep.append(st)
    if not keep:
        print("no steady steps found");
        return
    med_period = statistics.median(s["period"] for s in keep)
    keep = [s for s in keep if s["period"] < 1.5 * med_period]
    print(f"# steps found {len(steps)}, steady kept {len(keep)}, median step period {med_period:.1f} us")

    # build per-step segments
    eager_sorted = eager
    starts = [o["s"] for o in eager_sorted]
    import bisect

    def eager_between(a, b):
        i = bisect.bisect_left(starts, a)
        out = []
        while i < len(eager_sorted) and eager_sorted[i]["s"] < b:
            out.append(eager_sorted[i])
            i += 1
        return out

    recs = []
    for st in keep:
        d, t, nx = st["draft"], st["tgt"], st["nxt"]
        whole = sorted(d["ops"] + eager_between(d["s"], nx["s"]) + t["ops"], key=lambda o: (o["s"], o["e"]))
        ann = annotate(whole)
        ids_d = set(id(o) for o in d["ops"])
        ids_t = set(id(o) for o in t["ops"])
        # map annotated back by identity of the original dicts: use (s, e, n, c)
        key = lambda o: (o["s"], o["e"], o["n"], o["c"])
        kd = set(key(o) for o in d["ops"])
        kt = set(key(o) for o in t["ops"])
        for o in ann:
            k = key(o)
            o["seg"] = "draft" if k in kd else ("target" if k in kt else "eager")
        tops = [o for o in ann if o["seg"] == "target"]
        pro, layers, epi = split_layers(tops)
        t_first, t_last = tops[0]["s"], max(o["e"] for o in tops)
        pre = [o for o in ann if o["s"] < t_first and o["seg"] != "target"]
        draft_ops = [o for o in pre if o["seg"] == "draft"]
        eager_mid = [o for o in pre if o["seg"] == "eager"]
        tail_eager = [o for o in ann if o["s"] >= t_first and o["seg"] == "eager"]
        # eager ops overlapping the target graph window (other streams) vs after it
        tail_eager_after = [o for o in tail_eager if o["s"] >= t_last]
        tail_eager_inside = [o for o in tail_eager if o["s"] < t_last]
        recs.append(dict(st=st, ann=ann, draft=draft_ops, mid=eager_mid, pro=pro, layers=layers, epi=epi,
                         tail=tail_eager_after, inside=tail_eager_inside, t0=ann[0]["s"]))

    # ---------- one representative step ----------
    rep_i = args.dump_step if args.dump_step is not None else len(recs) // 2
    r = recs[rep_i]
    print(f"\n## Representative step #{rep_i} (period {r['st']['period']:.1f} us)")
    print(f"{'#':>4} {'seg':7} {'layer':5} {'start':>9} {'dur':>7} {'gap':>6} {'idle':>6} {'stream':>6} {'grid':>12} name")
    lay_of = {}
    for li, L in enumerate(r["layers"]):
        for o in L:
            lay_of[(o["s"], o["e"], o["n"], o["c"])] = str(li)
    for o in r["pro"]:
        lay_of[(o["s"], o["e"], o["n"], o["c"])] = "pro"
    for o in r["epi"]:
        lay_of[(o["s"], o["e"], o["n"], o["c"])] = "epi"
    for i, o in enumerate(r["ann"]):
        lab = lay_of.get((o["s"], o["e"], o["n"], o["c"]), "")
        g = "x".join(str(x) for x in o["grid"] if x)
        print(f"{i:4d} {o['seg']:7} {lab:5} {(o['s'] - r['t0']) / 1e3:9.1f} {o['d']:7.1f} {o['gap']:6.1f} {o['idle']:6.1f} "
              f"{o['st']:6d} {g:>12} {short(o['n'], 100)}")

    # ---------- aggregates ----------
    def agg_positional(seqs, title):
        sigs = collections.Counter(tuple(short(o["n"], 60) for o in s) for s in seqs)
        sig, cnt = sigs.most_common(1)[0]
        use = [s for s in seqs if tuple(short(o["n"], 60) for o in s) == sig]
        print(f"\n## {title}: {len(use)}/{len(seqs)} instances share the modal sequence ({len(sig)} ops)")
        print(f"{'pos':>4} {'med dur':>8} {'p10':>6} {'p90':>6} {'med gap':>8} {'s-gap':>6} {'med idle':>8} {'stream':>6} {'grid':>12} name")
        rows = []
        for p in range(len(sig)):
            ds = [s[p]["d"] for s in use]
            gs = [s[p]["gap"] for s in use]
            ids = [s[p]["idle"] for s in use]
            sg = [s[p]["sgap"] for s in use]
            o = use[0][p]
            q = statistics.quantiles(ds, n=10) if len(ds) >= 10 else [min(ds)] * 9 + [max(ds)]
            g = "x".join(str(x) for x in o["grid"] if x)
            row = dict(pos=p, name=short(o["n"], 140), full=o["n"][:300], dur=statistics.median(ds), p10=q[0], p90=q[-1],
                       gap=statistics.median(gs), idle=statistics.median(ids), sgap=statistics.median(sg),
                       stream=o["st"], grid=g, blk=o["blk"])
            rows.append(row)
            print(f"{p:4d} {row['dur']:8.2f} {row['p10']:6.1f} {row['p90']:6.1f} {row['gap']:8.2f} {row['sgap']:6.2f} {row['idle']:8.2f} "
                  f"{o['st']:6d} {g:>12} {short(o['n'], 100)}")
        # chains: maximal runs of consecutive ops each under SMALL us of work (median)
        # on the main stream only; side-stream ops are reported separately
        main = collections.Counter(x["stream"] for x in rows).most_common(1)[0][0]
        chains = []
        cur = []
        for x in [x for x in rows if x["stream"] == main] + [None]:
            if x is not None and x["dur"] < SMALL:
                cur.append(x)
                continue
            if len(cur) >= 2:
                wall = sum(c["dur"] + max(0.0, c["sgap"]) for c in cur)
                chains.append(dict(start=cur[0]["pos"], end=cur[-1]["pos"], n=len(cur), wall=wall,
                                   work=sum(c["dur"] for c in cur), names=[c["name"][-60:] for c in cur]))
            cur = []
        chains.sort(key=lambda c: -c["wall"])
        for c in chains:
            print(f"  chain pos {c['start']}-{c['end']}: {c['n']} launches, {c['wall']:.1f} us wall incl. gaps, "
                  f"{c['work']:.1f} us in kernels")
        tot_d = sum(x["dur"] for x in rows)
        tot_g = sum(max(0.0, x["gap"]) for x in rows)
        walls = [((max(o["e"] for o in s) - s[0]["s"]) / 1e3 + s[0]["gap"]) for s in use]
        print(f"  sum med dur {tot_d:.1f} us, sum med positive gaps {tot_g:.1f} us, med wall incl. leading gap "
              f"{statistics.median(walls):.1f} us, launches {len(sig)}")
        return dict(title=title, n=len(use), of=len(seqs), rows=rows, sum_dur=tot_d, sum_gap=tot_g,
                    wall=statistics.median(walls), chains=chains)

    out = {}
    nl = len(recs[0]["layers"])
    print(f"\n# target layers per step: {nl}")
    by_layer = collections.defaultdict(list)
    for r in recs:
        if len(r["layers"]) != nl:
            continue
        for li, L in enumerate(r["layers"]):
            by_layer[li].append(L)
    for li in range(nl):
        out[f"layer{li}"] = agg_positional(by_layer[li], f"target layer {li}")
    out["draft"] = agg_positional([r["draft"] for r in recs], "draft graph (+ nothing else)")
    out["mid"] = agg_positional([r["mid"] for r in recs if r["mid"]], "eager ops between draft and target graphs") \
        if any(r["mid"] for r in recs) else None
    out["pro"] = agg_positional([r["pro"] for r in recs], "target prologue (before layer 0)")
    out["epi"] = agg_positional([r["epi"] for r in recs], "target epilogue in graph (after last layer)")
    tails = [r["tail"] for r in recs if r["tail"]]
    if tails:
        out["tail"] = agg_positional(tails, "eager tail after target graph (accept, KV writes, next-step prep)")
    ins = [r["inside"] for r in recs if r["inside"]]
    if ins:
        out["inside"] = agg_positional(ins, "eager ops overlapping the target graph window")

    # ---------- per-step totals ----------
    def tot(seqs):
        return dict(n=statistics.median(len(s) for s in seqs),
                    kern=statistics.median(sum(o["d"] for o in s) for s in seqs),
                    idle=statistics.median(sum(o["idle"] for o in s) for s in seqs),
                    gap=statistics.median(sum(max(0.0, o["gap"]) for o in s) for s in seqs))
    print("\n## Per-step totals (medians over steps; idle = GPU idle before each op, gap = positive start-prev_end)")
    print(f"{'part':38} {'launches':>8} {'kernel us':>10} {'gap us':>8} {'idle us':>8}")
    parts = [("draft graph", [r["draft"] for r in recs]),
             ("eager between draft and target", [r["mid"] for r in recs]),
             ("target prologue", [r["pro"] for r in recs])]
    for li in range(nl):
        parts.append((f"target layer {li}", [r["layers"][li] for r in recs if len(r["layers"]) == nl]))
    parts += [("target epilogue (in graph)", [r["epi"] for r in recs]),
              ("eager overlapping target", [r["inside"] for r in recs]),
              ("eager tail after target", [r["tail"] for r in recs]),
              ("whole step (draft start -> last op)", [r["ann"] for r in recs])]
    tots = {}
    for name, seqs in parts:
        t = tot(seqs)
        tots[name] = t
        print(f"{name:38} {t['n']:8.0f} {t['kern']:10.1f} {t['gap']:8.1f} {t['idle']:8.1f}")
    print(f"{'step period (draft start -> next draft)':38} {'':8} {med_period:10.1f}")
    out["totals"] = tots
    out["period"] = med_period
    out["nsteps"] = len(recs)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1, default=str)


if __name__ == "__main__":
    main()
