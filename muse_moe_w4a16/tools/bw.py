"""Median graph-replay time (cold L2) of a submission per benchmark case, plus effective bandwidth."""
import sys, json, importlib.util, torch, statistics, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
idxs = [int(i) for i in sys.argv[2].split(',')] if len(sys.argv) > 2 else range(6)
reps = 20
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def cold():
    flush.sum()
x = torch.zeros(1, device='cuda'); g0 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g0): x.add_(1)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
ts = []
for _ in range(50):
    cold(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); g0.replay(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
fixed = statistics.median(ts)
for i in idxs:
    case = cases['benchmarks'][i]
    d = ref.generate_input(**case, device='cuda')
    ids = d['topk_ids']; loc = ids[ids < 32]; cnt = torch.bincount(loc.long(), minlength=32)
    nexp = int((cnt > 0).sum())
    out = sub.kernel_fn(d, st); torch.cuda.synchronize()
    ok, msg = ref.check_implementation(d, out, w)
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): sub.kernel_fn(d, st)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): o2 = sub.kernel_fn(d, st)
    ts = []
    for _ in range(reps):
        cold(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3 - fixed)
    ok2, msg2 = ref.check_implementation(d, o2, w)
    med = statistics.median(ts)
    gb = nexp * 28.3e6
    print(f"{case['load']:>10s}: experts {nexp:2d} pairs {loc.numel():3d} max {int(cnt.max()):3d} | median {med:7.1f} us (min {min(ts):7.1f} max {max(ts):7.1f}) | {gb/med/1e6:5.2f} TB/s | {'ok' if ok and ok2 else 'FAIL ' + msg2}")
fcntl.flock(lk, fcntl.LOCK_UN)
