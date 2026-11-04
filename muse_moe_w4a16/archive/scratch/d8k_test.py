"""D8K test: correctness vs the reference on judge-like routings (bs 2..8), then paired graph timing vs the production
A path (v338's _own_kernel_fn) with a cold L2 before every replay. usage (in the okc container, under the GPU lock):
python scratch/d8k_test.py [reps] [grid]"""
import os, sys, importlib.util, statistics, time
sys.path.insert(0, '/work/muse_moe_w4a16')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
import torch
import reference as ref

reps = int(sys.argv[1]) if len(sys.argv) > 1 else 200
grid_ov = int(sys.argv[2]) if len(sys.argv) > 2 else 0
spec = importlib.util.spec_from_file_location('v338', '/work/muse_moe_w4a16/sub_v338.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
spec2 = importlib.util.spec_from_file_location('d8k', '/work/muse_moe_w4a16/dev/d8k/d8k.py')
d8 = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(d8)
dev = 'cuda'
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev)
st = {"own": m._own_prepare(w)}
own = dict(st['own'])
if grid_ov:
    own['grid'] = grid_ov
    st['own'] = own  # (the A path at the same grid)
xf = [f for f in os.environ.get('D8FLAGS', '').split() if f]
mod = d8.d8k_module(list(d8.D8K_FLAGS) + xf)
print('D8K flags', xf, flush=True)
s8 = d8.d8k_state(dev)
print('D8K built', flush=True)

# correctness: fresh judge-like inputs, several calls in a row (the parity protocol), vs the fp32 reference
bad = 0
nchk = 0
for bs in ((2, 3, 4, 5, 6, 7, 8) if not grid_ov else (8,)):
    for seed in range(6 if not grid_ov else 2):
        data = ref.generate_input(bs, 'ep8', 9000 + 37 * bs + seed, device=dev)
        out = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
        d8.d8k_run(mod, data, own, s8, out)
        torch.cuda.synchronize()
        ok, msg = ref.check_implementation(data, out, w)
        nchk += 1
        if not ok:
            bad += 1
            print('MISMATCH bs', bs, 'seed', seed, msg, flush=True)
        # the A path on the same inputs: bitwise-close?
        oa = m._own_kernel_fn(data, st['own'])
        torch.cuda.synchronize()
        d = ((out.float() - oa.float()).norm() / oa.float().norm().clamp(min=1e-12)).item()
        if d > 2e-2:
            print('  vs A path rel diff %.4f bs %d seed %d' % (d, bs, seed), flush=True)
print('correctness: %d / %d ok' % (nchk - bad, nchk), flush=True)
if bad:
    sys.exit(1)

# timing: paired graph replays, cold L2 before each, fresh judge-like routings copied into the captured inputs
for bs in (8, 4):
    d0 = ref.generate_input(bs, 'ep8', 4242, device=dev)
    sx, sid, stw = d0['hidden_states'].clone(), d0['topk_ids'].clone(), d0['topk_weights'].clone()
    sdata = {'hidden_states': sx, 'topk_ids': sid, 'topk_weights': stw, 'config': d0['config']}
    o8 = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
    d8.d8k_run(mod, sdata, own, s8, o8); m._own_kernel_fn(sdata, st['own']); torch.cuda.synchronize()
    g8 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g8):
        d8.d8k_run(mod, sdata, own, s8, o8)
    ga = torch.cuda.CUDAGraph()
    with torch.cuda.graph(ga):
        oa = m._own_kernel_fn(sdata, st['own'])
    flush = torch.ones(64 << 22, dtype=torch.float32, device=dev)
    t8, ta = [], []
    for r in range(reps):
        d = ref.generate_input(bs, 'ep8', 50000 + r, device=dev)
        sx.copy_(d['hidden_states']); sid.copy_(d['topk_ids']); stw.copy_(d['topk_weights'])
        for which in ((0, 1) if r % 2 == 0 else (1, 0)):
            flush.sum()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); (g8 if which == 0 else ga).replay(); e1.record()
            torch.cuda.synchronize()
            (t8 if which == 0 else ta).append(e0.elapsed_time(e1) * 1e3)
        if r % 50 == 0:
            ok, msg = ref.check_implementation(d, o8, w)
            if not ok:
                print('graph MISMATCH', bs, r, msg, flush=True)
    rat = [ta[i] / t8[i] for i in range(len(t8))]
    print('bs %d: D8K med %.2f us | A path med %.2f us | median paired A/D8K %.4f (>1: D8K faster)' %
          (bs, statistics.median(t8), statistics.median(ta), statistics.median(rat)), flush=True)
    del flush
