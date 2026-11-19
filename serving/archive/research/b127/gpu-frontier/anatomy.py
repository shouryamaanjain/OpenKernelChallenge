#!/usr/bin/env python3
"""Per-layer anatomy by segment class (gpu-frontier, Nov 19) from an nsys sqlite (--cuda-graph-trace=node), built on
research/b99/census.py (same step / layer split):
    anatomy.py decode  DB [--pid PID] [--bs-graph GID] [--skip-first 3]
    anatomy.py prefill DB CLUSTER... [--pid PID] [--split-us 2000] [--list]
Classes: experts, attention (fused verify kernels / FA3 + its glue, qk-norm, KV store, norm-gate), GEMM (cuBLAS / CUTLASS
GEMMs + split-K reduces: QKV, o_proj, pooler, unpooler, router), routing, norm (residual boundaries, RMSNorm), small
(torch elementwise / copies / memsets), collective (NCCL / custom all-reduce / gathers). Per class: launches, kernel us
(sum of durations; side-stream overlap counted in full), and per segment: wall, GPU idle (time with no op running).
"""
import argparse
import bisect
import collections
import statistics
import sys

sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b99")
import census  # noqa: E402

CLASSES = ("experts", "attention", "GEMM", "routing", "norm", "small", "collective")


def cls(name):
    n = name.lower()
    if "nccl" in n or "cross_device" in n or "allreduce" in n or "all_gather" in n or "allgather" in n \
            or "multimem" in n or "reduce_scatter" in n:
        return "collective"
    if "moe_kernel" in n or "marlin" in n or "nvfp4_experts" in n:
        return "experts"
    if "routing_kernel" in n or "topk" in n:
        return "routing"
    if any(k in n for k in ("attn8", "lean8s", "flash::", "flashattn", "store_kvcache", "qk_rms_norm", "norm_gate",
                            "prepare_varlen")) or ("cutlass::device_kernel" in n):
        return "attention"
    if "nvjet" in n or "splitkreduce" in n or "gemm" in n or "cutlass" in n or "sm90_xmma" in n:
        return "GEMM"
    if "norm" in n:
        return "norm"
    return "small"


def summarize(seqs):
    """seqs: list of annotated op lists (one per instance). Mean per instance."""
    k = len(seqs)
    by = collections.defaultdict(lambda: [0.0, 0.0])
    for s in seqs:
        for o in s:
            c = cls(o["n"])
            by[c][0] += 1
            by[c][1] += o["d"]
    wall = statistics.fmean((max(o["e"] for o in s) - s[0]["s"]) / 1e3 for s in seqs if s)
    idle = statistics.fmean(sum(o["idle"] for o in s[1:]) for s in seqs if s)
    eager = statistics.fmean(sum(not o["graph"] for o in s) for s in seqs if s)
    n = statistics.fmean(len(s) for s in seqs)
    return dict(n=n, eager=eager, wall=wall, idle=idle, by={c: (by[c][0] / k, by[c][1] / k) for c in by})


def fmt(title, r):
    parts = "  ".join(f"{c} {r['by'][c][1]:.1f}/{r['by'][c][0]:.1f}" for c in CLASSES if c in r["by"])
    tot = sum(v[1] for v in r["by"].values())
    return (f"{title:34s} wall {r['wall']:9.1f} us  kernels {tot:9.1f}  idle {r['idle']:7.1f}  launches {r['n']:6.1f} "
            f"(eager {r['eager']:.1f})  | us/launches: {parts}")


def decode(a):
    ops = census.load(a.db, a.pid)
    graphs = census.group_graphs(ops)
    tgt = [g for g in graphs if g["attn"] >= 2]
    ids = collections.Counter(g["gid"] for g in tgt)
    gid = a.bs_graph if a.bs_graph is not None else ids.most_common(1)[0][0]
    eager = [o for o in ops if not o["graph"]]
    starts = [o["s"] for o in eager]

    def between(x, y):
        i = bisect.bisect_left(starts, x)
        out = []
        while i < len(eager) and eager[i]["s"] < y:
            out.append(eager[i])
            i += 1
        return out

    steps = []
    for idx, g in enumerate(graphs):
        if g["attn"] < 2 or g["gid"] != gid or idx < 1 or graphs[idx - 1]["attn"] >= 2:
            continue
        nxt = graphs[idx + 1] if idx + 1 < len(graphs) else None
        if nxt is None or nxt["attn"] >= 2:
            continue
        steps.append((graphs[idx - 1], g, nxt))
    if len(steps) > a.skip_first + 2:
        steps = steps[a.skip_first:]
    periods = [(n["s"] - d["s"]) / 1e3 for d, _, n in steps]
    med = statistics.median(periods)
    steps = [s for s, p in zip(steps, periods) if p < 1.5 * med]
    key = lambda o: (o["s"], o["e"], o["n"], o["c"])  # noqa: E731
    recs = []
    for d, t, nx in steps:
        whole = census.annotate(sorted(d["ops"] + between(d["s"], nx["s"]) + t["ops"], key=lambda o: (o["s"], o["e"])))
        kd, kt = set(key(o) for o in d["ops"]), set(key(o) for o in t["ops"])
        tops = [o for o in whole if key(o) in kt]
        pro, layers, epi = census.split_layers(tops)
        t_first, t_last = tops[0]["s"], max(o["e"] for o in tops)
        recs.append(dict(draft=[o for o in whole if key(o) in kd], pro=pro, layers=layers, epi=epi,
                         eager=[o for o in whole if key(o) not in kd and key(o) not in kt],
                         whole=whole, tgt=tops))
    nl = collections.Counter(len(r["layers"]) for r in recs).most_common(1)[0][0]
    recs = [r for r in recs if len(r["layers"]) == nl]
    print(f"# decode graph {gid}: {len(recs)} steady steps, median period {med:.1f} us, {nl} target layers")
    print(fmt("whole step", summarize([r["whole"] for r in recs])))
    print(fmt("draft graph", summarize([r["draft"] for r in recs])))
    print(fmt("eager (prep + tail)", summarize([r["eager"] for r in recs])))
    print(fmt("target graph", summarize([r["tgt"] for r in recs])))
    print(fmt("target prologue", summarize([r["pro"] for r in recs])))
    for li in range(nl):
        print(fmt(f"target layer {li}", summarize([r["layers"][li] for r in recs])))
    print(fmt("target epilogue", summarize([r["epi"] for r in recs])))


def prefill(a):
    ops = census.load(a.db, a.pid)
    graphs = census.group_graphs(ops)
    win = []
    for i, g in enumerate(graphs):
        if g["attn"] >= 2 and i > 0 and graphs[i - 1]["attn"] < 2 and len(graphs[i - 1]["ops"]) > 60:
            win.append((graphs[i - 1]["s"], g["e"]))
    rest = [o for o in ops if not any(x <= o["s"] <= y for x, y in win)]
    cl, cur, me = [], [], None
    for o in rest:
        if me is not None and (o["s"] - me) / 1e3 > a.split_us:
            cl.append(cur)
            cur = []
        cur.append(o)
        me = o["e"] if me is None else max(me, o["e"])
    cl.append(cur)
    if a.list:
        for k, c in enumerate(cl):
            wall = (max(o["e"] for o in c) - c[0]["s"]) / 1e3
            if wall > 2000:
                print(f"cluster {k}: {len(c)} ops, wall {wall / 1e3:.2f} ms, moe {sum('moe_kernel' in o['n'] for o in c)}, "
                      f"nccl {sum('nccl' in o['n'].lower() for o in c)}, graph ops {sum(o['graph'] for o in c)}")
        return
    per = collections.defaultdict(list)
    pre, post, whole = [], [], []
    for k in a.ks:
        c = census.annotate(cl[k])
        whole.append(c)
        anc = [i for i, o in enumerate(c) if a.anchor in o["n"]]
        st = [i - 1 for i in anc]
        pre.append(c[: st[0]])
        for li, (s, e) in enumerate(zip(st, st[1:] + [None])):
            seg = c[s:e] if e is not None else c[s:]
            if e is None:
                mi = max(i for i, o in enumerate(seg) if "moe_kernel" in o["n"])
                seg, tail = seg[: mi + 2], seg[mi + 2:]
                post.append(tail)
            per[li].append(seg)
    print(f"# later-turn passes {a.ks}")
    print(fmt("whole pass", summarize(whole)))
    print(fmt("pre (host prep + prologue)", summarize(pre)))
    for li in sorted(per):
        print(fmt(f"layer {li}", summarize(per[li])))
    print(fmt("post (epilogue, LM head, draft KV)", summarize(post)))


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
d = sub.add_parser("decode")
d.add_argument("db")
d.add_argument("--pid", type=int)
d.add_argument("--bs-graph", type=int)
d.add_argument("--skip-first", type=int, default=3)
p = sub.add_parser("prefill")
p.add_argument("db")
p.add_argument("ks", type=int, nargs="*")
p.add_argument("--pid", type=int)
p.add_argument("--split-us", type=float, default=2000)
p.add_argument("--anchor", default="_qk_rms_norm_fwd_kernel")
p.add_argument("--list", action="store_true")
a = ap.parse_args()
decode(a) if a.cmd == "decode" else prefill(a)
