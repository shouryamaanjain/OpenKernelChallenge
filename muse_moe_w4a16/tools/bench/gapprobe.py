"""Event time vs CUPTI kernel duration vs in-kernel trace span for graph replays after an L2 flush.
usage: python bench/gapprobe.py sub.py [shapes]"""
import sys, importlib.util, torch, fcntl, re, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TRACE = True
lab = open('/work/muse_moe_w4a16/tools/lab_template.py').read()
ns = {'torch': torch}
exec(re.search(r'(_DIAG_COUNTS = \{.*?\n\}\n)', lab, re.S).group(1), ns)
exec(re.search(r'(def _diag_inputs\(.*?"config": \{.*?\}\}\n)', lab, re.S).group(1), ns)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
shapes = sys.argv[2].split(',') if len(sys.argv) > 2 else ['d1', 'v1', 'd16n']
from torch.profiler import profile, ProfilerActivity
for name in shapes:
    bs, counts = ns['_DIAG_COUNTS'][name]
    d = ns['_diag_inputs'](bs, counts, 'cuda')
    for _ in range(2): sub.kernel_fn(d, st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): sub.kernel_fn(d, st)
    evs, spans, ends, starts = [], [], [], []
    for rep in range(9):
        flush.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        evs.append(a.elapsed_time(b) * 1e3)
        tr = sub._module().get_trace().view(132, 128).double()
        t0 = tr[:, 0][tr[:, 0] > 0].min()
        ok = (tr[:, 7] > t0) & (tr[:, 7] - t0 < 5e6)
        spans.append(((tr[:, 7][ok].max() - t0) / 1000).item())
        starts.append(((tr[:, 0][tr[:, 0] > 0].max() - t0) / 1000).item())
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for rep in range(9):
            flush.sum()
            g.replay()
        torch.cuda.synchronize()
    durs = [e.device_time for e in prof.events() if 'moe_kernel' in e.name]
    print(f"{name:5s} ev {statistics.median(evs):6.2f}  cupti {statistics.median(durs) if durs else float('nan'):6.2f}  "
          f"trace t0->max end {statistics.median(spans):6.2f}  start skew {statistics.median(starts):5.2f}", flush=True)
