"""Per-kernel breakdown + graph replay time (cold L2) of one layer implementation on several benchmark cases, one
prepare(). Judge-like router seed (dev/run_judge.py's patch).
usage: python dev/prof_multi.py impl.py IDX[,IDX...] [reps]"""
import collections, json, os, sys
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401  (patches generate_weights' router seed)
from run import Impl, capture, flush_l2, gen, gpu_lock, load_module
pdir = "/work/muse_decode_layer"
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
cases = json.load(open(os.path.join(pdir, "cases.json")))
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
impl = Impl(os.path.abspath(sys.argv[1]), "impl", weights)
idxs = [int(x) for x in sys.argv[2].split(",")]
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 20
lock = gpu_lock()
lock.__enter__()
for ix in idxs:
    case = cases["benchmarks"][ix]
    data = gen(ref, case, weights, seed=case.get("seed", 1))
    g, _ = capture(impl, data)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        flush_l2()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    ts.sort()
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            flush_l2()
            g.replay()
        torch.cuda.synchronize()
    tot, cnt = collections.OrderedDict(), collections.Counter()
    for ev in prof.events():
        if ev.device_type == torch.autograd.DeviceType.CUDA:
            nm = ev.name
            if "reduce_kernel" in nm or "ReduceOp" in nm:
                continue
            tot[nm] = tot.get(nm, 0.0) + ev.device_time_total
            cnt[nm] += 1
    print(f"== case {ix} {case.get('load')} {case.get('layer')}: replay median {ts[len(ts) // 2]:.1f} us (min {ts[0]:.1f})", flush=True)
    s = 0.0
    for nm, t in sorted(tot.items(), key=lambda kv: -kv[1]):
        per = t / reps
        s += per
        print(f"   {per:8.2f} us x{cnt[nm] / reps:4.1f}  {nm[:110]}")
    print(f"   sum {s:.1f} us", flush=True)
    del g
lock.__exit__(None, None, None)
