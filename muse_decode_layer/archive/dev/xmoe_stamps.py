"""In-layer stamps of the external (alygg77) MoE kernel: -DOKC_DEBUG=1 build, per-CTA globaltimer at entry (before the
PDL wait), after routing, after the x gather, after phase A (W13), after phase B (W2). Shapes v16 / v32 sliding,
judge-like router. usage: python dev/xmoe_stamps.py layer_dev.py"""
import os, sys, importlib.util, fcntl, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
st = L.prepare(w)
xs = st["xmoe"]
dbg = torch.zeros(132 * 8, dtype=torch.int64, device="cuda")
_src0 = L._X_CUDA_SRC
assert _src0.count("#define OKC_DEBUG 0") == 1
L._X_CUDA_SRC = _src0.replace("#define OKC_DEBUG 0", "#ifndef OKC_DEBUG\n#define OKC_DEBUG 0\n#endif")   # debug build only
xe_dbg = L._X__ext(tuple(L._X__main_defines(xs["sfx"])) + xs["sfx"] + ("-DOKC_DEBUG=1",))
L._X_CUDA_SRC = _src0


def _run_dbg(st_, pn, ids, wts, moe, data, T):
    xe_dbg.okc_set_pdl(1)
    xe_dbg.okc_run(xs["w"], xs["scratch"] + [dbg], pn, ids, wts, moe, data["local_start"], xs["cnt"], xs["grid"])


L._xmoe_run = _run_dbg
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)   # after prepare / compiles: only the GPU work holds the lock
cases = {c["load"] + " " + c["layer"]: c for c in __import__("json").load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]}
for name in ("verify 16 sliding", "verify 32 sliding", "verify 32 full"):
    case = cases[name]
    data = H.gen(ref, case, w, seed=case.get("seed", 1))
    rows = []
    for rep in range(5):
        dbg.zero_()
        L.kernel_fn(data, st)
        torch.cuda.synchronize()
        d = dbg.view(132, 8).cpu().double()
        t0 = d[:, 0].min()
        rows.append({k: [(d[c, k] - t0).item() / 1e3 for c in range(132)] for k in (0, 1, 7, 6, 2, 3)})
    med = lambda v: statistics.median(v)
    print(f"== {name} (us after the first CTA entry; median over CTAs, median of 5 calls)")
    for k, lbl in ((0, "entry"), (1, "routed"), (7, "gathered"), (6, "joined"), (2, "phase A end"), (3, "phase B end")):
        meds = [med(r[k]) for r in rows]; mins = [min(r[k]) for r in rows]; maxs = [max(r[k]) for r in rows]
        print(f"   {lbl:12s} min {med(mins):8.2f}  med {med(meds):8.2f}  max {med(maxs):8.2f}")
