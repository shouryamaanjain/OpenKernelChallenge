"""Cold- vs warm-instruction-cache replays of a submission (L2 flushed before every timed replay in both).
cold: flush -> SGLang replay (evicts our code from the SM i-caches) -> flush -> timed replay   (the judge's situation)
warm: flush -> our replay (same inputs: same per-CTA code paths)  -> flush -> timed replay
usage: python scratch/icache_probe.py sub.py [--grid 80] [--reps 40] [--bs 32,128,256]   (run under flock)"""
import argparse, importlib.util, os, statistics, sys, json
import torch
PDIR = "/work/muse_moe_w4a16"; sys.path.insert(0, PDIR)
ap = argparse.ArgumentParser(); ap.add_argument("sub"); ap.add_argument("--grid", type=int, default=0)
ap.add_argument("--reps", type=int, default=40); ap.add_argument("--bs", default="32,128,256"); ap.add_argument("--seed0", type=int, default=777)
args = ap.parse_args()
def load(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
ref = load(os.path.join(PDIR, "reference.py"), "reference")
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def flush(): FL.sum()
def set_grid(st, g):
    if isinstance(st, dict):
        for k in list(st.keys()):
            if k == "grid" and isinstance(st[k], int): st[k] = g
            else: set_grid(st[k], g)
def capture(fn, data):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn(data)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): out = fn(data)
    torch.cuda.synchronize(); return g
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
b = load(os.path.join(PDIR, "baseline.py"), "baseline"); bst = b.prepare(w)
m = load(os.path.abspath(args.sub), "sub"); st = m.prepare(w)
if args.grid: set_grid(st, args.grid)
torch.cuda.synchronize()
for bs in [int(x) for x in args.bs.split(",")]:
    data = ref.generate_input(bs, "ep8", 4242, device="cuda")
    gb = capture(lambda d: b.kernel_fn(d, bst), data); gs = capture(lambda d: m.kernel_fn(d, st), data)
    tc, tw = [], []
    for r in range(args.reps):
        fresh = ref.generate_input(bs, "ep8", args.seed0 + r, device="cuda")
        for k in ("hidden_states", "topk_ids", "topk_weights"): data[k].copy_(fresh[k])
        torch.cuda.synchronize()
        for mode in ((0, 1) if r % 2 == 0 else (1, 0)):
            flush()
            (gs if mode else gb).replay()   # mode 1 = warm (our code), 0 = cold (SGLang's code in the i-caches)
            flush()
            a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs.replay(); e.record(); torch.cuda.synchronize()
            (tw if mode else tc).append(a.elapsed_time(e) * 1e3)
    mc, mw = statistics.median(tc), statistics.median(tw)
    rat = statistics.median([c / x for c, x in zip(tc, tw)])
    print(f"bs{bs}: cold-icache {mc:7.2f} us | warm-icache {mw:7.2f} us | diff {mc - mw:+6.2f} us ({(mc / mw - 1) * 100:+.1f}%) paired ratio {rat:.4f}", flush=True)
