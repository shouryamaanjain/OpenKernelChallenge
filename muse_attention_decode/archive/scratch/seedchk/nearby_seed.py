"""Nearby-shape check (the final review reruns entries on shapes near the scored ones): our layer vs SGLang's
baseline, judge-style (graph replays, cold L2, alternating, fixed cost subtracted), plus a correctness check.
python nearby.py layer.py "1:sliding:1,15:sliding:1,17:sliding:1,33:sliding:1,15:sliding:8,17:sliding:8,33:sliding:8"
(batch:layer:q_len[,...]); env REPS (default 20)."""
import os, sys, statistics, importlib.util, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401  (judge router seed through H.load_module)
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
REPS = int(os.environ.get("REPS", "20"))
spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
B = H.load_module("/work/muse_decode_layer/baseline.py", "baseline")
shapes = [tuple(x.split(":")) for x in sys.argv[2].split(",")]
st = L.prepare(w)
sb = B.prepare(w)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)   # after prepare / compiles
fixed = H.graph_fixed_cost()
print(f"fixed graph cost {fixed:.2f} us", flush=True)
for sh in shapes:
    bs, layer, ql = sh[:3]
    ctx = int(sh[3]) if len(sh) > 3 else 80000
    case = {"batch": int(bs), "ctx": ctx, "layer": layer, "page": 1, "dist": "soft", "q_len": int(ql)}
    if int(bs) > 1:
        case["spread"] = "agentic"
    data = H.gen(ref, case, w, int(os.environ.get("SEED", "12345")))
    g1, o1 = H.capture(lambda d: L.kernel_fn(d, st), data)
    g2, o2 = H.capture(lambda d: B.kernel_fn(d, sb), data)
    g1.replay(); torch.cuda.synchronize()
    ok = H.check(ref, data, o1, w)
    t = H.time_pair([g1, g2], REPS, fixed)
    a, b = statistics.median(t[0]), statistics.median(t[1])
    print(f"bs {bs:>3} {layer:7s} q_len {ql} ctx {ctx:6d}: T {int(bs) * int(ql):4d} ours {a:7.1f} us  sglang {b:7.1f} us  speedup {b / a:5.2f}  "
          f"check {'ok' if ok[0] else 'FAIL ' + str(ok[1])[:80]}", flush=True)
