"""XPRE sizing (decode layer request, Nov 4): XMOE (W32 build at T <= 32, MAIN above) vs XMOE_pre (routing image +
xA precomputed: scratch/layer/build_xpre.py) on the decode layer's routing histograms, plus the one-CTA image builder
(okc_prep) alone. Graph replays, cold L2 before each, alternating order, 40 reps per histogram; prints medians and the
XMOE_pre output error vs XMOE. (xA for XMOE_pre comes from the preceding XMOE replay on the same inputs.)
usage: python scratch/xpre_bench.py [grid]   (takes the GPU lock)"""
import json, os, random, statistics, sys
import torch

PDIR = "/work/muse_moe_w4a16"
sys.path.insert(0, PDIR)
sys.path.insert(0, os.path.join(PDIR, "tools"))
from judge_local import load, gpu_lock, flush_l2  # noqa: E402

grid = int(sys.argv[1]) if len(sys.argv) > 1 else 0
hists = json.load(open(os.path.join(PDIR, "scratch", "layer_route_hist.json")))
SHAPES = [("d32s", 32), ("d32f", 32), ("v16s", 128), ("v16f", 128), ("v32s", 256), ("v32f", 256)]


def make_inputs(T, counts, seed):
    rng = random.Random(seed)
    experts = rng.sample(range(32), len(counts))
    rows = [[] for _ in range(T)]
    for e, c in zip(experts, counts):
        for t in rng.sample(range(T), c):
            rows[t].append(e)
    for t in range(T):
        rows[t] = rows[t] + rng.sample(range(32, 256), 8 - len(rows[t]))
        rng.shuffle(rows[t])
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.rand((T, 8), generator=gen, device="cuda") + 0.05
    return (torch.randn((T, 4096), generator=gen, device="cuda").to(torch.bfloat16),
            torch.tensor(rows, dtype=torch.int32, device="cuda"), (w / w.sum(-1, keepdim=True)).float().contiguous())


ref = load(os.path.join(PDIR, "reference.py"), "reference")
torch.manual_seed(0)
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
m = load(os.path.join(PDIR, "scratch", "sub_v296_xpre.py"), "xpre")
st = m.prepare(weights)
est = st["ext"]
G = grid or est["grid"]
sfx = est.get("sfx", ())
main = m._X__ext(tuple(m._X__main_defines(sfx)) + tuple(sfx))
w32 = m._X__ext(tuple(m._X__main_defines(sfx)) + tuple(m._X_W32_EXTRA) + tuple(sfx))
img = torch.zeros(int(main.okc_xpre_img_bytes()) + 4096, dtype=torch.uint8, device="cuda")
img32 = torch.zeros(int(w32.okc_xpre_img_bytes()) + 4096, dtype=torch.uint8, device="cuda")
dbg = torch.zeros(1 << 16, dtype=torch.int64, device="cuda")
print(f"grid {G}; image bytes MAIN {main.okc_xpre_img_bytes()} / W32 {w32.okc_xpre_img_bytes()}", flush=True)

with gpu_lock():
    for key, T in SHAPES:
        ext, sc, im = (w32, est["scratch32"], img32) if T <= 32 else (main, est["scratch"], img)
        sc = list(sc)
        res = {"xmoe": [], "pre": [], "prep": []}
        errs = []
        for k, counts in enumerate(hists[key]):
            x, ids, tw = make_inputs(T, counts, 5000 + 17 * k)
            out_n = torch.empty((T, 4096), dtype=torch.bfloat16, device="cuda")
            out_p = torch.empty((T, 4096), dtype=torch.bfloat16, device="cuda")
            fn_n = lambda: ext.okc_run(est["w"], sc, x, ids, tw, out_n, est["lo"], est["cnt"], G)  # noqa: E731
            fn_p = lambda: ext.okc_run(est["w"], sc + [dbg, im], x, ids, tw, out_p, est["lo"], est["cnt"], G)  # noqa: E731
            fn_i = lambda: ext.okc_prep(ids, im, T, est["lo"], est["cnt"])  # noqa: E731
            for _ in range(2):
                fn_n(); fn_i(); fn_p()
            torch.cuda.synchronize()
            errs.append(float((out_p.float() - out_n.float()).norm() / out_n.float().norm()))
            graphs = {}
            for tag, fn in (("xmoe", fn_n), ("prep", fn_i), ("pre", fn_p)):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    fn()
                graphs[tag] = g
            torch.cuda.synchronize()
            times = {t: [] for t in graphs}
            ev = {}
            for rep in range(40):
                # xmoe first (it refreshes xA), then prep and pre on the same inputs
                for tag in ("xmoe", "prep", "pre"):
                    flush_l2()
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record(); graphs[tag].replay(); b.record()
                    ev[tag] = (a, b)
                torch.cuda.synchronize()
                for tag, (a, b) in ev.items():
                    times[tag].append(a.elapsed_time(b) * 1e3)
            for tag in times:
                res[tag].append(statistics.median(times[tag]))
            del graphs
        med = {t: statistics.mean(v) for t, v in res.items()}
        print(f"{key:5s} T={T:3d} | xmoe {med['xmoe']:7.1f} | pre {med['pre']:7.1f} (saves {med['xmoe'] - med['pre']:5.2f} us) | "
              f"prep {med['prep']:5.2f} us (raw graph, incl. launch) | pre-vs-xmoe err max {max(errs):.1e}", flush=True)
