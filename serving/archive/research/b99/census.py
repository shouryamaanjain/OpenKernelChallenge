#!/usr/bin/env python3
"""Kernel census of DFlash decode steps and later-turn prefills from an nsys sqlite export
(--cuda-graph-trace=node). Derived from rig/decode_anatomy/analyze.py (same step / layer split).

    census.py decode  DB.sqlite [--pid PID] [--json out.json] [--skip-first 3]
    census.py prefill DB.sqlite [--pid PID] [--min-ms 5] [--max-ms 400]
    census.py graphs  DB.sqlite                # per process: graph ids, replay counts, op counts
    census.py pids    DB.sqlite

A decode step = draft graph replay -> eager -> target-verify graph replay -> eager tail until the next draft
replay. The target graph is the one whose kernels include >= 2 attention anchors. Layers inside it are split at
the attention anchor; a layer ends at its second norm-residual boundary kernel.

Per position: mean / median duration, mean gap to the NEXT op in start order (next.start - this.end; negative =
overlap), same-stream gap before it (its critical-path wait when on the main stream).
"""
import argparse
import bisect
import collections
import json
import re
import sqlite3
import statistics

ATTN_ANCHORS = ("attn8_kernel", "attn8w_kernel", "lean8s_kernel", "verify_attention", "FlashAttnFwdSm90",
                "attn8")
BOUNDARY = ("norm_residual",)


def short(name, n=90):
    name = name.replace("(anonymous namespace)", "anon").replace("<unnamed>", "anon")
    if name.startswith("void "):
        name = name[5:]
    prev = None
    while prev != name:
        prev = name
        name = re.sub(r"<[^<>]*>", "", name)
    name = re.sub(r"\(.*", "", name)
    return name.strip()[-n:]


def load(path, pid=None):
    db = sqlite3.connect(path)
    S = dict(db.execute("select id, value from StringIds"))
    rt = dict((c, S[n]) for c, n in db.execute("select correlationId, nameId from CUPTI_ACTIVITY_KIND_RUNTIME"))
    ops = []
    q = ("select start, end, streamId, correlationId, graphId, demangledName, gridX, gridY, gridZ, blockX, globalPid "
         "from CUPTI_ACTIVITY_KIND_KERNEL")
    for st, en, sid, corr, gid, dn, gx, gy, gz, bx, gp in db.execute(q):
        if pid is not None and gp != pid:
            continue
        ops.append(dict(s=st, e=en, st=sid, c=corr, g=gid, n=S[dn], grid=(gx, gy, gz), blk=bx, k="K", pid=gp))
    for tbl, label in (("CUPTI_ACTIVITY_KIND_MEMSET", "memset"), ("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy")):
        try:
            cols = [r[1] for r in db.execute(f"PRAGMA table_info({tbl})")]
            extra = ", copyKind" if "copyKind" in cols else ", 0"
            gcol = ", graphId" if "graphId" in cols else ", NULL"
            for st, en, sid, corr, nb, ck, gid, gp in db.execute(
                f"select start, end, streamId, correlationId, bytes{extra}{gcol}, globalPid from {tbl}"
            ):
                if pid is not None and gp != pid:
                    continue
                kind = {1: "HtoD", 2: "DtoH", 8: "DtoD", 10: "PtoP"}.get(ck, str(ck)) if label == "memcpy" else ""
                ops.append(dict(s=st, e=en, st=sid, c=corr, g=gid, n=f"[{label} {kind} {nb}B]".replace("  ", " "),
                                grid=(0, 0, 0), blk=0, k="M", pid=gp))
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
            by.setdefault((o["pid"], o["c"]), []).append(o)
    gl = []
    for (pid, c), lst in by.items():
        lst.sort(key=lambda o: (o["s"], o["e"]))
        gid = collections.Counter(o["g"] for o in lst).most_common(1)[0][0]
        gl.append(dict(c=c, pid=pid, ops=lst, s=lst[0]["s"], e=max(o["e"] for o in lst), gid=gid,
                       attn=sum(any(a in o["n"] for a in ATTN_ANCHORS) and "Combine" not in o["n"] for o in lst)))
    gl.sort(key=lambda g: g["s"])
    return gl


def annotate(seq):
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
    for a, b in zip(out, out[1:]):
        a["ngap"] = (b["s"] - a["e"]) / 1e3
    if out:
        out[-1]["ngap"] = 0.0
    return out


def split_layers(tops):
    attn = [i for i, o in enumerate(tops) if any(a in o["n"] for a in ATTN_ANCHORS) and "Combine" not in o["n"]]
    bnd = [i for i, o in enumerate(tops) if any(b in o["n"] for b in BOUNDARY)]
    ends = []
    for a in attn:
        after = [b for b in bnd if b > a]
        ends.append(after[1] if len(after) >= 2 else None)
    starts = [None] * len(attn)
    for k in range(1, len(attn)):
        starts[k] = ends[k - 1] + 1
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


def positional(seqs, title, quiet=False):
    sigs = collections.Counter(tuple(short(o["n"], 60) for o in s) for s in seqs)
    sig, cnt = sigs.most_common(1)[0]
    use = [s for s in seqs if tuple(short(o["n"], 60) for o in s) == sig]
    rows = []
    for p in range(len(sig)):
        ds = [s[p]["d"] for s in use]
        o = use[0][p]
        g = "x".join(str(x) for x in o["grid"] if x)
        rows.append(dict(pos=p, name=short(o["n"], 140), full=o["n"][:400], mean=statistics.fmean(ds),
                         med=statistics.median(ds), ngap=statistics.fmean(s[p]["ngap"] for s in use),
                         sgap=statistics.median(s[p]["sgap"] for s in use), idle=statistics.fmean(s[p]["idle"] for s in use),
                         stream=o["st"], grid=g, blk=o["blk"]))
    walls = [(max(o["e"] for o in s) - s[0]["s"]) / 1e3 for s in use]
    res = dict(title=title, n=len(use), of=len(seqs), rows=rows, sum_mean=sum(r["mean"] for r in rows),
               wall=statistics.fmean(walls), launches=len(sig))
    if not quiet:
        print(f"\n## {title}: {len(use)}/{len(seqs)} instances share the modal sequence ({len(sig)} ops); "
              f"mean wall {res['wall']:.1f} us, sum of mean durations {res['sum_mean']:.1f} us")
        print(f"{'pos':>4} {'mean':>7} {'med':>7} {'gap>':>6} {'sgap':>6} {'idle':>5} {'strm':>5} {'grid':>10} name")
        for r in rows:
            print(f"{r['pos']:4d} {r['mean']:7.2f} {r['med']:7.2f} {r['ngap']:6.2f} {r['sgap']:6.2f} {r['idle']:5.2f} "
                  f"{r['stream']:5d} {r['grid']:>10} {short(r['full'], 110)}")
    return res


def decode(args):
    ops = load(args.db, args.pid)
    graphs = group_graphs(ops)
    tgt = [g for g in graphs if g["attn"] >= 2]
    tg_ids = collections.Counter(g["gid"] for g in tgt)
    if not tg_ids:
        print("no target graphs"); return
    gid = args.bs_graph if args.bs_graph is not None else tg_ids.most_common(1)[0][0]
    print(f"# target graph replays by graphId: {dict(tg_ids)}; using {gid}")
    eager = [o for o in ops if not o["graph"]]
    starts = [o["s"] for o in eager]

    def eager_between(a, b):
        i = bisect.bisect_left(starts, a)
        out = []
        while i < len(eager) and eager[i]["s"] < b:
            out.append(eager[i]); i += 1
        return out

    steps = []
    for idx, g in enumerate(graphs):
        if g["attn"] < 2 or g["gid"] != gid:
            continue
        j = idx - 1
        if j < 0 or graphs[j]["attn"] >= 2:
            continue
        draft = graphs[j]
        nxt = graphs[idx + 1] if idx + 1 < len(graphs) else None
        if nxt is None or nxt["attn"] >= 2:
            continue
        prev_t = graphs[j - 1] if j - 1 >= 0 else None
        steps.append(dict(draft=draft, tgt=g, nxt=nxt, prev=prev_t))
    keep, run, last_end = [], 0, None
    for st in steps:
        st["period"] = (st["nxt"]["s"] - st["draft"]["s"]) / 1e3
        contiguous = (st["prev"] is not None and st["prev"]["attn"] >= 2 and st["prev"]["gid"] == gid
                      and last_end is not None and (st["draft"]["s"] - last_end) / 1e3 < args.max_gap_us)
        run = run + 1 if contiguous else 0
        last_end = st["tgt"]["e"]
        if run >= args.skip_first:
            keep.append(st)
    if not keep:
        print("no steady steps"); return
    med_period = statistics.median(s["period"] for s in keep)
    keep = [s for s in keep if s["period"] < 1.5 * med_period]
    print(f"# steps found {len(steps)}, steady kept {len(keep)}, median period {med_period:.1f} us, "
          f"mean {statistics.fmean(s['period'] for s in keep):.1f} us")
    recs = []
    key = lambda o: (o["s"], o["e"], o["n"], o["c"])
    for st in keep:
        d, t, nx = st["draft"], st["tgt"], st["nxt"]
        whole = sorted(d["ops"] + eager_between(d["s"], nx["s"]) + t["ops"], key=lambda o: (o["s"], o["e"]))
        ann = annotate(whole)
        kd = set(key(o) for o in d["ops"]); kt = set(key(o) for o in t["ops"])
        for o in ann:
            k = key(o)
            o["seg"] = "draft" if k in kd else ("target" if k in kt else "eager")
        tops = [o for o in ann if o["seg"] == "target"]
        pro, layers, epi = split_layers(tops)
        t_first, t_last = tops[0]["s"], max(o["e"] for o in tops)
        pre = [o for o in ann if o["s"] < t_first and o["seg"] != "target"]
        recs.append(dict(st=st, ann=ann, draft=[o for o in pre if o["seg"] == "draft"],
                         mid=[o for o in pre if o["seg"] == "eager"], pro=pro, layers=layers, epi=epi,
                         tail=[o for o in ann if o["s"] >= t_last and o["seg"] == "eager"],
                         inside=[o for o in ann if t_first <= o["s"] < t_last and o["seg"] == "eager"],
                         t0=ann[0]["s"]))
    out = dict(nsteps=len(recs), period_med=med_period, period_mean=statistics.fmean(r["st"]["period"] for r in recs))
    nl = collections.Counter(len(r["layers"]) for r in recs).most_common(1)[0][0]
    recs = [r for r in recs if len(r["layers"]) == nl]
    for li in range(nl):
        out[f"layer{li}"] = positional([r["layers"][li] for r in recs], f"target layer {li}")
    for part, title in (("draft", "draft graph"), ("mid", "eager between draft and target graphs"),
                        ("pro", "target prologue (in graph, before layer 0)"),
                        ("epi", "target epilogue (in graph, after last layer)"),
                        ("inside", "eager ops overlapping the target graph"),
                        ("tail", "eager tail after the target graph")):
        seqs = [r[part] for r in recs if r[part]]
        if seqs:
            out[part] = positional(seqs, title)
    # totals per part: mean launches, kernel us, GPU idle us, wall
    def tot(seqs):
        seqs = [s for s in seqs]
        return dict(n=statistics.fmean(len(s) for s in seqs),
                    kern=statistics.fmean(sum(o["d"] for o in s) for s in seqs),
                    idle=statistics.fmean(sum(o["idle"] for o in s) for s in seqs),
                    wall=statistics.fmean(((max(o["e"] for o in s) - s[0]["s"]) / 1e3) if s else 0.0 for s in seqs))
    parts = [("draft graph", [r["draft"] for r in recs]), ("eager between draft and target", [r["mid"] for r in recs]),
             ("target prologue", [r["pro"] for r in recs])]
    for li in range(nl):
        parts.append((f"target layer {li}", [r["layers"][li] for r in recs]))
    parts += [("target epilogue", [r["epi"] for r in recs]), ("eager overlapping target", [r["inside"] for r in recs]),
              ("eager tail", [r["tail"] for r in recs]), ("whole step", [r["ann"] for r in recs])]
    print("\n## Per-step totals (means over steps)")
    print(f"{'part':34} {'launches':>8} {'kernel us':>10} {'idle us':>8} {'wall us':>8}")
    tots = {}
    for name, seqs in parts:
        t = tot(seqs)
        tots[name] = t
        print(f"{name:34} {t['n']:8.1f} {t['kern']:10.1f} {t['idle']:8.1f} {t['wall']:8.1f}")
    out["totals"] = tots
    # one representative step, full list
    r = recs[len(recs) // 2]
    if args.dump:
        print(f"\n## representative step (period {r['st']['period']:.1f} us)")
        for i, o in enumerate(r["ann"]):
            print(f"{i:4d} {o['seg']:6} {(o['s'] - r['t0']) / 1e3:9.1f} {o['d']:7.2f} {o['ngap']:6.2f} {o['st']:5d} "
                  f"{short(o['n'], 110)}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1, default=str)


def prefill(args):
    """Clusters of GPU work outside decode steps; per cluster: kernels by name (count, total us, mean us)."""
    ops = load(args.db, args.pid)
    graphs = group_graphs(ops)
    # decode windows: draft graph start .. next draft start, for every target replay with an attention anchor
    windows = []
    for idx, g in enumerate(graphs):
        if g["attn"] >= 2 and g["gid"] is not None:
            j = idx - 1
            if j >= 0 and graphs[j]["attn"] < 2 and len(graphs[j]["ops"]) > 60:
                windows.append((graphs[j]["s"], g["e"]))
    in_dec = lambda o: any(a <= o["s"] <= b for a, b in windows)
    rest = [o for o in ops if not in_dec(o)]
    # cluster by idle > args.split_us
    clusters, cur, me = [], [], None
    for o in rest:
        if me is not None and (o["s"] - me) / 1e3 > args.split_us:
            clusters.append(cur); cur = []
        cur.append(o)
        me = o["e"] if me is None else max(me, o["e"])
    if cur:
        clusters.append(cur)
    print(f"# {len(windows)} decode windows; {len(clusters)} clusters of other GPU work")
    for k, c in enumerate(clusters):
        kern = sum((o["e"] - o["s"]) / 1e3 for o in c)
        wall = (max(o["e"] for o in c) - c[0]["s"]) / 1e3
        moe = sum("moe_kernel" in o["n"] for o in c)
        if not (args.min_ms * 1e3 <= wall <= args.max_ms * 1e3):
            continue
        print(f"\n## cluster {k}: {len(c)} ops, wall {wall / 1e3:.2f} ms, kernel {kern / 1e3:.2f} ms, "
              f"moe_kernel launches {moe}, graph ops {sum(o['graph'] for o in c)}")
        by = collections.defaultdict(list)
        for o in c:
            by[short(o["n"], 100)].append((o["e"] - o["s"]) / 1e3)
        for n, ds in sorted(by.items(), key=lambda kv: -sum(kv[1]))[: args.top]:
            print(f"  {sum(ds):9.1f} us {len(ds):5d} x {statistics.fmean(ds):8.2f}  {n}")


def graphs_cmd(args):
    ops = load(args.db)
    gl = group_graphs(ops)
    c = collections.Counter((g["pid"], g["gid"], len(g["ops"]), g["attn"]) for g in gl)
    for (pid, gid, n, a), k in sorted(c.items(), key=lambda kv: tuple(-1 if x is None else x for x in kv[0])):
        if k >= args.min_replays:
            print(f"pid {pid} graphId {gid}: {k} replays, {n} ops, {a} attention anchors")


def pids_cmd(args):
    db = sqlite3.connect(args.db)
    for gp, n, t in db.execute("select globalPid, count(*), sum(end-start) from CUPTI_ACTIVITY_KIND_KERNEL group by globalPid"):
        print(gp, n, f"{t / 1e6:.1f} ms")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decode"); d.add_argument("db"); d.add_argument("--pid", type=int)
    d.add_argument("--json"); d.add_argument("--skip-first", type=int, default=3); d.add_argument("--bs-graph", type=int); d.add_argument("--max-gap-us", type=float, default=20000)
    d.add_argument("--dump", action="store_true")
    p = sub.add_parser("prefill"); p.add_argument("db"); p.add_argument("--pid", type=int)
    p.add_argument("--min-ms", type=float, default=5); p.add_argument("--max-ms", type=float, default=400)
    p.add_argument("--split-us", type=float, default=2000); p.add_argument("--top", type=int, default=40)
    g = sub.add_parser("graphs"); g.add_argument("db"); g.add_argument("--min-replays", type=int, default=1)
    q = sub.add_parser("pids"); q.add_argument("db")
    args = ap.parse_args()
    {"decode": decode, "prefill": prefill, "graphs": graphs_cmd, "pids": pids_cmd}[args.cmd](args)


if __name__ == "__main__":
    main()
