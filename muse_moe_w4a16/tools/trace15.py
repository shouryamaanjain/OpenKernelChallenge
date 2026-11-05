"""Timeline summary of one graph replay (cold L2) of a v15-style kernel (MOE_TRACE slots).
usage: python tools/trace15.py sub.py bench_index [reps]"""
import sys, json, importlib.util, torch, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)
sub.TRACE = True
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
case = cases['benchmarks'][int(sys.argv[2])]
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
d = ref.generate_input(**case, device='cuda')
for _ in range(2): sub.kernel_fn(d, st)
torch.cuda.synchronize()
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): sub.kernel_fn(d, st)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): sub.kernel_fn(d, st)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
res = []
warm = len(sys.argv) > 4 and sys.argv[4] == 'warm'
for rep in range(int(sys.argv[3]) if len(sys.argv) > 3 else 5):
    if warm: g.replay()
    else: flush.sum()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); g.replay(); b.record(); torch.cuda.synchronize()
    res.append(a.elapsed_time(b) * 1e3)
fcntl.flock(lk, fcntl.LOCK_UN)
print('event times (us):', ' '.join(f'{x:.1f}' for x in res))
tr = sub._module().get_trace().view(132, 128).cpu().long()
t0 = int(tr[:, 0].min())
def us(v): return (v - t0) / 1000.0
def stat(name, vals):
    v = torch.tensor([x for x in vals if x is not None], dtype=torch.float64)
    if v.numel(): print(f'{name:28s} min {v.min():7.2f} med {v.median():7.2f} max {v.max():7.2f}')
G = 132
n0 = tr[:, 120]; n1 = tr[:, 121]; w0 = tr[:, 122]; w1 = tr[:, 123]
print(f'items/CTA phase0: min {int(n0.min())} max {int(n0.max())} (W {int(w0.min())}-{int(w0.max())}); phase1: min {int(n1.min())} max {int(n1.max())} (W {int(w1.min())}-{int(w1.max())})')
stat('routed', [us(tr[b, 1]) for b in range(G)])
stat('first data (w0)', [us(tr[b, 2]) for b in range(G) if tr[b, 2] > 0])
p0end = [us(tr[b, 10 + int(n0[b]) - 1]) for b in range(G) if 0 < n0[b] <= 100]
stat('phase0 last item done', p0end)
stat('phase1 first desc seen', [us(tr[b, 3]) for b in range(G) if tr[b, 3] > 0])
first1 = [us(tr[b, 10 + int(n0[b])]) for b in range(G) if n1[b] > 0 and n0[b] + 1 <= 100]
stat('phase1 first item done', first1)
stat('consumer loop end', [us(tr[b, 5]) for b in range(G)])
stat('combine end', [us(tr[b, 6]) for b in range(G)])
stat('ready2 (combine CTA)', [us(tr[b, 126]) for b in range(G) if tr[b, 126] > tr[b, 0] > 0])
stat('z loaded (combine CTA)', [us(tr[b, 127]) for b in range(G) if tr[b, 127] > tr[b, 0] > 0])
stat('kernel end', [us(tr[b, 7]) for b in range(G)])
mhz = [(int(tr[b, 125]) - int(tr[b, 124])) / max(1, int(tr[b, 7]) - int(tr[b, 0])) * 1000 for b in range(G)]
stat('SM clock MHz', mhz)
# per-item intervals (A units only approx: items within phase 0 excluding W)
iv = []
for b in range(G):
    k = int(n0[b])
    for i in range(int(w0[b]) + 1, min(k, 100)):
        iv.append((int(tr[b, 10 + i]) - int(tr[b, 9 + i])) / 1000.0)
stat('phase0 A-item interval', iv)
# W items: duration of each W unit (completion-to-completion; first one from first data)
wd = []
for b in range(G):
    for i in range(int(w0[b])):
        if 10 + i >= 110: break
        start = int(tr[b, 9 + i]) if i > 0 else int(tr[b, 2])
        wd.append((int(tr[b, 10 + i]) - start) / 1000.0)
stat('phase0 W-item duration', wd)
stat('producer first TMA', [us(tr[b, 110]) for b in range(G) if tr[b, 110] > 0])
stat('loader first arrive', [us(tr[b, 111]) for b in range(G) if tr[b, 111] > 0])
stat('consumer loop entry', [us(tr[b, 112]) for b in range(G) if tr[b, 112] > 0])
stat('first B loaded', [us(tr[b, 113]) for b in range(G) if tr[b, 113] > 0])
wdur = [(int(tr[b, 119]) - int(tr[b, 118])) / 1000.0 for b in range(G) if int(tr[b, 119]) > int(tr[b, 118]) > 0]
stat('first W unit (start->end)', wdur)
nvs = [int(tr[b, 117]) for b in range(G) if int(tr[b, 119]) > 0]
print('first W unit nv values:', sorted(set(nvs)))
