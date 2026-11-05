"""Paired D1K A/B (same process, cold L2 before every replay, alternating order) on judge-like bs-1 routings.
usage: SUB=sub_x.py AFLAGS='...' BFLAGS='...' python scratch/d1pair.py [grid] [reps]"""
import os, sys, importlib.util, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import torch
import reference as ref
grid = int(sys.argv[1]) if len(sys.argv) > 1 else 0
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 200
sub = os.environ.get('SUB', 'sub_v341p.py')
spec = importlib.util.spec_from_file_location('subm', '/work/muse_moe_w4a16/' + sub)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
dev = 'cuda'
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev)
own = m._own_prepare(w)
if grid: own['grid'] = grid
fa = list(m._D1K_FLAGS) + [f for f in os.environ.get('AFLAGS', '').split() if f]
fb = list(m._D1K_FLAGS) + [f for f in os.environ.get('BFLAGS', '').split() if f]
ma, mb = m._d1k_module(fa), m._d1k_module(fb)
sa, sb = m._d1k_state(dev), m._d1k_state(dev)
d0 = ref.generate_input(1, 'ep8', 1, device=dev)
sx, sid, stw = d0['hidden_states'].clone(), d0['topk_ids'].clone(), d0['topk_weights'].clone()
sd = {'hidden_states': sx, 'topk_ids': sid, 'topk_weights': stw, 'config': d0['config']}
oa = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev); ob = torch.empty_like(oa)
fns = {'A': lambda: m._d1k_run(ma, sd, own, sa, oa), 'B': lambda: m._d1k_run(mb, sd, own, sb, ob)}
graphs = {}
for k, f in fns.items():
    f(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        f()
    graphs[k] = g
flush = torch.ones(64 << 22, dtype=torch.float32, device=dev)
res = {}
bad = 0
for r in range(reps):
    d = ref.generate_input(1, 'ep8', 777000 + r, device=dev)
    sx.copy_(d['hidden_states']); sid.copy_(d['topk_ids']); stw.copy_(d['topk_weights'])
    ids = d['topk_ids'][0].tolist(); E = sum(1 for e in ids if e < 32)
    t = {}
    for k in (('A', 'B') if r % 2 == 0 else ('B', 'A')):
        flush.sum()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); graphs[k].replay(); e1.record(); torch.cuda.synchronize()
        t[k] = e0.elapsed_time(e1) * 1e3
    if r % 25 == 0:
        ok, msg = ref.check_implementation(d, ob, w)
        if not ok or not torch.equal(oa, ob):
            bad += 1; print('MISMATCH/DIFF r', r, ok, msg, torch.equal(oa, ob), flush=True)
    res.setdefault(E, []).append((t['A'], t['B']))
print('grid %d A=%s B=%s' % (own['grid'], os.environ.get('AFLAGS', ''), os.environ.get('BFLAGS', '')), flush=True)
allr = []
for E in sorted(res):
    v = res[E]
    ra = [a / b for a, b in v]; allr += ra
    print('E=%d n %3d: A %.2f | B %.2f us | median A/B %.4f (>1: B faster)' % (E, len(v), statistics.median(a for a, _ in v), statistics.median(b for _, b in v), statistics.median(ra)), flush=True)
print('all: median A/B %.4f, checks bad %d' % (statistics.median(allr), bad), flush=True)
