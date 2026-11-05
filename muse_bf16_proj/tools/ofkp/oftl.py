"""o-proj (wgemm, N 8192 K 1024) per-CTA stamps in the layer graph, d1 s vs v1 s (judge-like flush before each replay).
Times relative to the earliest PDL release (k2) of the replay; medians over 30 replays."""
import sys, json, importlib.util, statistics as S
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
st = L.prepare(w)
L._OFKP = int(sys.argv[2]) if len(sys.argv) > 2 else 0
print('OFKP', L._OFKP)
E = L._load()
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
for c in cases:
    if (c["load"], c["layer"]) not in (("decode 16", "sliding"), ("decode 32", "sliding")):
        continue
    cc = {k: v for k, v in c.items() if k not in ("load", "weight", "repeats")}
    data = H.gen(ref, cc, w, c["seed"])
    g, out = H.capture(lambda d: L.kernel_fn(d, st), data)
    agg = {}
    for r in range(30):
        H.flush_l2(); g.replay(); torch.cuda.synchronize()
        tl = E.of_tl_get(1024 * 8).view(1024, 8)
        n = int((tl[:, 0] > 0).sum())
        tl = tl[:n].clone(); 0
        rel = int(tl[:, 1].min())
        f = lambda k: (tl[:, k] - rel).float() / 1e3
        for nm, v in (("entry", f(0)), ("release", f(1)), ("x_landed", f(2)), ("chunk0", f(3)), ("lastchunk", f(6)), ("loop_done", f(4)), ("stored", f(5))):
            agg.setdefault(nm, []).append((float(v.min()), float(v.median()), float(v.max())))
        agg.setdefault("n", []).append((n, n, n))
    print(f"== {c['load']} {c['layer']}: CTAs {agg['n'][0][0]} (min / med / max over CTAs, us from the first PDL release)")
    for nm, v in agg.items():
        if nm == "n": continue
        print(f"  {nm:10s} " + " / ".join(f"{S.median(x[i] for x in v):7.2f}" for i in range(3)), flush=True)
    # zero the stamps so a stale lastpre does not leak
    torch.cuda.synchronize()
