"""Pre-validate a decode-layer candidate against a base in ONE process (no submit/check): judge-like routing
(dev.run_judge), H.check of the candidate on the 12 scored cases and on nearby shapes, then paired CUDA-graph timing
(base / candidate / base-null, interleaved, cold L2) per case and seed. Per-case: median us of base and candidate,
delta us and %, null delta (noise). Ends with a weighted summary over the scored cases (sliding 46 : full 16 per load).
usage: python scratch/layer_prevalidate.py CAND.py [BASE.py] [seeds] [reps] [scored|nearby|all]"""
import os, sys, json, importlib.util, fcntl, statistics, time, math
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
cand = sys.argv[1]
base = sys.argv[2] if len(sys.argv) > 2 else "/work/muse_decode_layer/sub_final62d.py"
nseed = int(sys.argv[3]) if len(sys.argv) > 3 else 3
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 30
which = sys.argv[5] if len(sys.argv) > 5 else "all"
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


B = load(base, "lay_base")
C = load(cand, "lay_cand")
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
tmpl = {(c["load"], c["layer"]): c for c in cases}
near = []
for layer in ("sliding",):
    for b in (2, 8, 24, 64):
        c = dict(tmpl[("decode 16", layer)]); c["batch"] = b; c["load"] = "near decode %d" % b; near.append(c)
    for b in (2, 4, 8):
        c = dict(tmpl[("verify 16", layer)]); c["batch"] = b; c["load"] = "near verify %d" % b; near.append(c)
todo = (cases if which in ("scored", "all") else []) + (near if which in ("nearby", "all") else [])
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
t0 = time.time()
stB = B.prepare(w)
stC = C.prepare(w)
flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
res = {}
fails = []
for c in todo:
    cc = {kk: v for kk, v in c.items() if kk not in ("load", "weight", "repeats")}
    dl, dn = [], []
    for k in range(nseed):
        data = H.gen(ref, {**cc, "seed": c["seed"] + 977 * k}, w, c["seed"])
        try:
            outC = C.kernel_fn(data, stC); torch.cuda.synchronize()
            ok = H.check(ref, data, outC, w)
        except Exception as e:
            ok = (False, "EXC " + str(e)[:120])
        if not (ok[0] if isinstance(ok, tuple) else ok):
            fails.append((c["load"], c["layer"], k, str(ok)[:160]))
            print("FAIL %s %s seed %d: %s" % (c["load"], c["layer"], k, str(ok)[:160]), flush=True)
            continue
        gs = {}
        for n, M, s in (("base", B, stB), ("cand", C, stC), ("null", B, stB)):
            for _ in range(2):
                M.kernel_fn(data, s)
            torch.cuda.synchronize()
            g, _ = H.capture(lambda d, M=M, s=s: M.kernel_fn(d, s), data)
            gs[n] = g
        t = {n: [] for n in gs}
        for r in range(reps):
            for n in (list(gs) if r % 2 == 0 else list(gs)[::-1]):
                flush.zero_()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); gs[n].replay(); e1.record(); torch.cuda.synchronize()
                t[n].append(e0.elapsed_time(e1) * 1e3)
        mb, mc, mn = (statistics.median(t[n]) for n in ("base", "cand", "null"))
        ref_us = (mb + mn) / 2
        dl.append((ref_us, mc)); dn.append(mn - mb)
        print("%s %s seed %d: base %.2f | cand %.2f us (%+.2f%%) | null %+.2f us" % (
            c["load"], c["layer"], k, ref_us, mc, 100 * (ref_us - mc) / ref_us, mn - mb), flush=True)
        del gs
    if dl:
        sp = [r / c_ for r, c_ in dl]
        res[(c["load"], c["layer"])] = (statistics.median(r for r, _ in dl), statistics.median(c_ for _, c_ in dl),
                                        math.exp(sum(math.log(x) for x in sp) / len(sp)), c.get("weight", 0))
print("\n=== summary (candidate %s vs base %s) ===" % (os.path.basename(cand), os.path.basename(base)))
for (ld, ly), (b_, c_, s_, wt) in res.items():
    print("%-18s %-8s base %8.2f cand %8.2f us   speedup %+.2f%%" % (ld, ly, b_, c_, 100 * (s_ - 1)))
sc = [(s_, wt) for (ld, ly), (b_, c_, s_, wt) in res.items() if not ld.startswith("near") and wt]
if sc:
    tw = sum(wt for _, wt in sc)
    print("scored weighted-geomean speedup %+.2f%% over %d cases" % (100 * (math.exp(sum(wt * math.log(s_) for s_, wt in sc) / tw) - 1), len(sc)))
print("FAILS: %d %s" % (len(fails), fails[:4]))
print("done in %.0f s" % (time.time() - t0), flush=True)
