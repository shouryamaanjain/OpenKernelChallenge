# DBG timeline of XMOE vs XMOE_pre (W32 build, the layer's d32s histogram 0, grid 80)
import json, os, sys, random, torch
sys.path.insert(0, "/work/muse_moe_w4a16"); sys.path.insert(0, "/work/muse_moe_w4a16/tools")
from judge_local import load, gpu_lock, flush_l2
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
hists = json.load(open("/work/muse_moe_w4a16/scratch/layer_route_hist.json"))
ref = load("/work/muse_moe_w4a16/reference.py", "reference"); torch.manual_seed(0)
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
m = load("/work/muse_moe_w4a16/scratch/sub_v296_xpre.py", "xpre"); st = m.prepare(weights); est = st["ext"]; sfx = est.get("sfx", ())
w32 = m._X__ext(tuple(m._X__main_defines(sfx)) + tuple(m._X_W32_EXTRA) + tuple(sfx) + ("-DOKC_DEBUG=1",))
G = 80
img = torch.zeros(int(w32.okc_xpre_img_bytes()) + 4096, dtype=torch.uint8, device="cuda")
x, ids, tw = make_inputs(32, hists["d32s"][0], 5000)
out = torch.empty((32, 4096), dtype=torch.bfloat16, device="cuda")
names = {0: "start", 1: "routed", 7: "gathered", 6: "joined", 2: "A done", 3: "B done", 4: "barrier", 5: "final"}
n2 = {6: "w-tma0", 5: "x-tma0", 7: "cons-st0"}
with gpu_lock():
    for mode in ("xmoe", "pre", "xmoe", "pre"):
        dbg = torch.zeros(G * 40 + G * 4 * 32 * 8, dtype=torch.int64, device="cuda")
        sc = list(est["scratch32"]) + ([dbg, img] if mode == "pre" else [dbg])
        if mode == "pre":
            w32.okc_prep(ids, img, 32, est["lo"], est["cnt"])
        for _ in range(3):
            flush_l2(); dbg.zero_(); torch.cuda.synchronize()
            w32.okc_run(est["w"], sc, x, ids, tw, out, est["lo"], est["cnt"], G)
            torch.cuda.synchronize()
        tt = dbg[:G * 8].view(G, 8).cpu().double(); t00 = tt[:, 0][tt[:, 0] > 0].min()
        t2 = dbg[G * 8:G * 8 + G * 32].view(G, 32).cpu().double()
        part = []
        for k in (0, 1, 7, 6, 2, 3, 4, 5):
            col = tt[:, k][tt[:, k] > 0]
            if col.numel(): v = ((col - t00) / 1000).sort().values; part.append(f"{names[k]} {v[len(v)//2]:.1f}")
        for k in (6, 5, 7):
            col = t2[:, k][t2[:, k] > 0]
            if col.numel(): v = ((col - t00) / 1000).sort().values; part.append(f"{n2[k]} {v[len(v)//2]:.1f}")
        print(mode, " | ".join(part), flush=True)
        if mode == "pre":
            j = (tt[:, 6] - t00) / 1000; w = (t2[:, 6] - t00) / 1000; xg = (t2[:, 5] - t00) / 1000; c0 = (t2[:, 7] - t00) / 1000
            for c in (0, 1, 2, 40, 79):
                print(f"   cta {c}: joined {j[c]:.2f} | w-tma0 {w[c]:.2f} | x-tma0 {xg[c]:.2f} | cons-st0 {c0[c]:.2f}", flush=True)
