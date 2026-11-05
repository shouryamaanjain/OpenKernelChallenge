"""Graph-replay time (cold L2, events) vs the kernel's own duration (CUPTI via torch profiler) per diagnostic shape."""
import sys, importlib.util, torch, re, statistics, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
lab = open('/work/muse_moe_w4a16/tools/lab_template.py').read()
ns = {'torch': torch}
exec(re.search(r'(_DIAG_COUNTS = \{.*?\n\}\n)', lab, re.S).group(1), ns)
exec(re.search(r'(def _diag_inputs\(.*?"config": \{.*?\}\}\n)', lab, re.S).group(1), ns)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
from torch.profiler import profile, ProfilerActivity
for name in sys.argv[2].split(','):
    bs, counts = ns['_DIAG_COUNTS'][name]
    d = ns['_diag_inputs'](bs, counts, 'cuda')
    for _ in range(2): sub.kernel_fn(d, st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): sub.kernel_fn(d, st)
    evs = []
    for rep in range(10):
        flush.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        evs.append(a.elapsed_time(b) * 1e3)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for rep in range(10):
            flush.sum(); g.replay()
        torch.cuda.synchronize()
    ks = [e for e in prof.events() if e.device_type.name == 'CUDA']
    durs = {}
    for e in ks:
        durs.setdefault(e.name[:60], []).append(e.device_time_total if hasattr(e, 'device_time_total') else e.cuda_time_total)
    print(f"{name}: event median {statistics.median(evs):.1f} us")
    for k, v in durs.items(): print(f"   {k:60s} n={len(v)} median {statistics.median(v):.1f} us")
