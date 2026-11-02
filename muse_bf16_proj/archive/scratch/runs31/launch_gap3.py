# Event-timed (judge-style: flush, event, replay, event; median of 301) one-kernel graphs of EMPTY kernels: does the grid
# size change the measured time the way the globaltimer gaps (launch_gap2.py) suggest?
import os, statistics, torch, importlib.util, sys
sys.argv = [sys.argv[0]]
spec = importlib.util.spec_from_file_location('lg2', 'scratch/runs31/launch_gap2.py')
src = open('scratch/runs31/launch_gap2.py').read()
src = src[:src.index('ts = torch.zeros(4')]   # reuse the extension definition only
ns = {}; exec(compile(src, 'lg2', 'exec'), ns)
E = ns['E']
tl = torch.zeros(1024 * 2, dtype=torch.int64, device='cuda'); sink = torch.zeros(1024, device='cuda')
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
z = torch.zeros(1, device='cuda')
gs = {'tiny add': graph(lambda: z.add_(1))}
for grid, block in ((1, 32), (1, 512), (144, 512), (256, 512), (512, 256)):
    gs[f'empty {grid}x{block}'] = graph(lambda grid=grid, block=block: E.body(tl, sink, grid, block, 8192, 0, 0))
names = list(gs); ev = {k: [] for k in names}
for r in range(301):
    for k in (names if r % 2 == 0 else names[::-1]):
        FL.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); gs[k].replay(); b.record(); ev[k].append((a, b))
torch.cuda.synchronize()
t = {k: statistics.median(a.elapsed_time(b) * 1e3 for a, b in v) for k, v in ev.items()}
for k in names: print(f"{k:18s} {t[k]:6.2f} us  (- tiny add {t[k] - t['tiny add']:+.2f})", flush=True)
