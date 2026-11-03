"""Layer-like routings timed on each MoE path. Routings come from the decode layer's in-layer histograms
(scratch/layer_route_hist.json: per shape, sorted tokens per local expert): each repetition takes one histogram, puts
it on random distinct local experts and random distinct tokens, fills the other routes with remote experts, and times
every path's graph on the same inputs after a cold-L2 read (judge_local style, graph fixed cost subtracted).
Paths: own = our A path (b8 / b32 MPASS; full build above 32), w32 = external W32 build (M <= 32), main = external
MAIN build, d1k = D1K (M = 1).
usage: python scratch/layerroute.py [--grid 80] [--reps 40] [--shapes v1s,d16s,...] sub_v296.py  (takes the GPU lock)"""
import argparse, json, math, os, random, statistics, sys
import torch

PDIR = "/work/muse_moe_w4a16"
sys.path.insert(0, PDIR)
sys.path.insert(0, os.path.join(PDIR, "tools"))
from judge_local import load, gpu_lock, flush_l2, fixed_cost, capture  # noqa: E402

T_OF = {"d1": 1, "v1": 8, "d16": 16, "d32": 32, "v16": 128, "v32": 256}


def make_routing(T, hist, rng, dev):
    experts = rng.sample(range(32), len(hist))
    ids = [[] for _ in range(T)]
    for e, c in zip(experts, hist):
        for t in rng.sample(range(T), c):
            ids[t].append(e)
    rows = []
    for t in range(T):
        row = ids[t] + rng.sample(range(32, 256), 8 - len(ids[t]))
        rng.shuffle(row)
        rows.append(row)
    w = torch.rand((T, 8), device=dev) + 0.05
    return torch.tensor(rows, dtype=torch.int32, device=dev), (w / w.sum(-1, keepdim=True)).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sub")
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--grid", type=int, default=0)
    ap.add_argument("--shapes", default="v1s,v1f,d16s,d16f,d32s,d32f,v16s,v16f,v32s,v32f")
    ap.add_argument("--paths", default=None, help="comma list (default: every path that covers the shape)")
    ap.add_argument("--check-every", type=int, default=8)
    args = ap.parse_args()
    hists = json.load(open(os.path.join(PDIR, "scratch", "layer_route_hist.json")))
    ref = load(os.path.join(PDIR, "reference.py"), "reference")
    torch.manual_seed(0)
    weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
    m = load(os.path.abspath(args.sub), "sub0")
    st = m.prepare(weights)
    if args.grid:
        def set_grid(s, g):
            if isinstance(s, dict):
                for k in list(s.keys()):
                    if k == "grid" and isinstance(s[k], int):
                        s[k] = g
                    else:
                        set_grid(s[k], g)
        set_grid(st, args.grid)
        print(f"grid -> {args.grid}", flush=True)

    def main_fn(d):
        old = m._X_W32_MAX_M
        m._X_W32_MAX_M = 0
        try:
            return m._X_kernel_fn(d, st["ext"])
        finally:
            m._X_W32_MAX_M = old

    def ownfull_fn(d):  # our full build (A + W units, experts with many tokens on the W path) at any M
        old = m._bucket
        m._bucket = lambda M: 0
        try:
            return m._own_kernel_fn(d, st["own"])
        finally:
            m._bucket = old

    def paths(T):
        p = []
        if T == 1:
            p.append(("d1k", lambda d: m.kernel_fn(d, st)))
        p.append(("own", lambda d: m._own_kernel_fn(d, st["own"])))
        if T <= m._X_W32_MAX_M:
            p.append(("w32", lambda d: m._X_kernel_fn(d, st["ext"])))
        p.append(("main", main_fn))
        if T <= 32:
            p.append(("ownfull", ownfull_fn))
        if args.paths:
            keep = args.paths.split(",")
            p = [x for x in p if x[0] in keep]
        return p

    rng = random.Random(12345)
    with gpu_lock():
        fixed = fixed_cost()
        print(f"graph fixed cost {fixed:.2f} us (subtracted); reps {args.reps}", flush=True)
        for key in args.shapes.split(","):
            T = T_OF[key[:-1]]
            hl = hists[key]
            data = ref.generate_input(T, "ep8", 4242, device="cuda")
            ids, tw = make_routing(T, hl[0], rng, "cuda")
            data["topk_ids"].copy_(ids)
            data["topk_weights"].copy_(tw)
            ps = paths(T)
            graphs = [capture(fn, data) for _, fn in ps]
            times = [[] for _ in ps]
            nfail = 0
            for r in range(args.reps):
                fresh = ref.generate_input(T, "ep8", 900000 + r, device="cuda")
                ids, tw = make_routing(T, hl[r % len(hl)], rng, "cuda")
                data["hidden_states"].copy_(fresh["hidden_states"])
                data["topk_ids"].copy_(ids)
                data["topk_weights"].copy_(tw)
                torch.cuda.synchronize()
                n = len(ps)
                order = [(r + j) % n for j in range(n)]
                if r % 2:
                    order = order[::-1]
                evs = {}
                for i in order:
                    flush_l2()
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record(); graphs[i][0].replay(); b.record()
                    evs[i] = (a, b)
                torch.cuda.synchronize()
                for i in range(n):
                    times[i].append(max(evs[i][0].elapsed_time(evs[i][1]) * 1e3 - fixed, 0.05))
                if args.check_every and r % args.check_every == 0:
                    for i, (name, _) in enumerate(ps):
                        ok, msg = ref.check_implementation(data, graphs[i][1], weights)
                        if not ok:
                            nfail += 1
                            print(f"  CHECK FAIL {name} {key} rep {r}: {msg}", flush=True)
            base = 0
            line = f"{key:>5s} T={T:<3d} " + " | ".join(f"{name} {statistics.median(times[i]):7.1f}" for i, (name, _) in enumerate(ps))
            for i in range(1, len(ps)):
                rat = [(times[i][k] + times[i][k + 1]) / (times[base][k] + times[base][k + 1]) for k in range(0, args.reps - 1, 2)]
                line += f" | {ps[i][0]}/{ps[base][0]} {100 * (statistics.median(rat) - 1):+.1f}%"
            if nfail:
                line += f" | {nfail} CHECK FAILS"
            print(line, flush=True)


if __name__ == "__main__":
    main()
