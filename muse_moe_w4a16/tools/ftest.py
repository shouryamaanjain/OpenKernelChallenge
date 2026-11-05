"""Fused small-batch kernel: correctness vs the reference (bs 1/4/8, several routings), repeat determinism of the
output tolerance, and cold-L2 graph timing against v71.
usage: python tools/ftest.py [fused_module.py] [--time] [--flags=-DX,-DY]"""
import sys, os, importlib.util, statistics, fcntl, time
sys.path.insert(0, '/work/muse_moe_w4a16')
import torch
import reference as ref

args = [a for a in sys.argv[1:] if not a.startswith('--')]
modpath = args[0] if args else '/work/muse_moe_w4a16/fused1.py'
flags = [a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--flags=')]
spec = importlib.util.spec_from_file_location('fmod', modpath); F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
if flags: F.FEXTRA = flags[0].split(',')
spec = importlib.util.spec_from_file_location('sub', '/work/muse_moe_w4a16/sub_v71.py'); V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)

dev = 'cuda'
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev)
t0 = time.time()
st = V.prepare(w)
w2f = torch.empty((32, 32, 256, 8, 144), dtype=torch.uint8, device=dev)
for e in range(32):
    w2f[e] = F.repack_w2f(w['w2'][e], w['w2_sf'][e], V._e5m3, V._place)
y = torch.zeros((32 * 8 * 4096,), dtype=torch.float32, device=dev)
tcnt = torch.zeros((8,), dtype=torch.int32, device=dev)
m = F.fmodule()
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
split, wsm = F.sm_split('cuda')
print('sm split: weights min %.1f max %.1f' % (min(x for x in wsm if x > 0), max(wsm)), flush=True)
print(f'prepare + build {time.time() - t0:.1f}s', flush=True)


def fused(data):
    x = data['hidden_states'].contiguous()
    out = torch.empty((x.shape[0], 4096), dtype=torch.bfloat16, device=dev)
    m.fused_forward(x, data['topk_ids'].contiguous(), data['topk_weights'].contiguous(), data['config']['local_start'],
                    st['w1'], w2f, st['gs1'], st['gs2'], st['postw'], y, tcnt, split, out, st['grid'])
    return out


bad = 0
for bs in (1, 4, 8):
    for seed in range(12):
        dist = 'skewed' if seed % 4 == 3 else 'normal'
        data = ref.generate_input(bs, 'ep8', 4242 + 17 * seed + bs, dist=dist, device=dev)
        out = fused(data)
        torch.cuda.synchronize()
        ok, msg = ref.check_implementation(data, out, w)
        if not ok:
            bad += 1
            print(f'FAIL bs {bs} seed {seed} {dist}: {msg}', flush=True)
    print(f'bs {bs}: checked 12 routings', flush=True)
# y and the token counters must be back to zero after every call
print('y clean', bool((y == 0).all()), 'tcnt clean', bool((tcnt == 0).all()), 'failures', bad, flush=True)

if '--time' in sys.argv:
    flush = torch.empty(96 << 20, dtype=torch.float32, device=dev)
    def gtime(fn, data, reps=30):
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            fn(data); fn(data)
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                fn(data)
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            flush.fill_(1.0)
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1000)
        return statistics.median(ts)
    def v71(data):
        return V.kernel_fn(data, st)
    for bs in (1, 8):
        rf, rv = [], []
        for seed in range(6):
            data = ref.generate_input(bs, 'ep8', 9000 + seed, device=dev)
            rf.append(gtime(fused, data)); rv.append(gtime(v71, data))
        print(f'bs {bs}: fused {statistics.median(rf):6.1f} us  v71 {statistics.median(rv):6.1f} us  (per seed fused {[round(v,1) for v in rf]} v71 {[round(v,1) for v in rv]})', flush=True)
