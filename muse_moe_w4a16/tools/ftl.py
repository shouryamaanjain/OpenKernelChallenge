"""Fused kernel timeline (globaltimer traces) and timing under debug switches.
usage: python tools/ftl.py [flag,flag...]   (always adds -DFTRACE for the trace build)"""
import sys, importlib.util, statistics, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import torch
import reference as ref

extra = [f for f in (sys.argv[1].split(',') if len(sys.argv) > 1 and sys.argv[1] else []) if f]
spec = importlib.util.spec_from_file_location('fmod', '/work/muse_moe_w4a16/fused1.py'); F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
F.FEXTRA = ['-DFTRACE'] + extra
spec = importlib.util.spec_from_file_location('sub', '/work/muse_moe_w4a16/sub_v71.py'); V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)
dev = 'cuda'
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev)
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
flush = torch.empty(96 << 20, dtype=torch.float32, device=dev)


def fused(data):
    x = data['hidden_states']
    out = torch.empty((x.shape[0], 4096), dtype=torch.bfloat16, device=dev)
    m.fused_forward(x, data['topk_ids'], data['topk_weights'], data['config']['local_start'],
                    st['w1'], w2f, st['gs1'], st['gs2'], st['postw'], y, tcnt, split, out, st['grid'])
    return out


names = {1: 'setup', 2: 'data0', 3: 'w2start', 5: 'consdone', 6: 'fenced', 7: 'end', 10: 'cmb0', 12: 'cmbroutes', 13: 'cmbloads', 11: 'cmb1'}
for bs in (1, 8):
    data = ref.generate_input(bs, 'ep8', 9000, device=dev)
    for d in (data['hidden_states'], data['topk_ids'], data['topk_weights']): pass
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        fused(data); fused(data); torch.cuda.synchronize()
        with torch.cuda.graph(g):
            fused(data)
    torch.cuda.synchronize()
    ts = []
    for rep in range(10):
        flush.fill_(1.0)
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1000)
    tr = m.get_ftrace().view(132, 32).double()
    t0 = tr[:, 0].min()
    rel = (tr - t0) / 1000.0
    line = f'bs {bs}: graph {statistics.median(ts):6.1f} us |'
    for k, nm in names.items():
        col = rel[:, k]
        if k >= 10:
            col = col[col > 0]
        line += f' {nm} {col.min():.1f}/{col.median():.1f}/{col.max():.1f}' if len(col) else f' {nm} -'
    print(line, '| combiners', int((tr[:, 8] > 0).sum()), flush=True)
    if '--cta' in sys.argv:
        order = rel[:, 5].argsort()
        for i in list(order[:6]) + list(order[-10:]):
            i = int(i)
            print(f'  cta {i:3d}: nsl {int(tr[i,16])} pairs {int(tr[i,17])} N0 {int(tr[i,18])} N1 {int(tr[i,19])} e0 {int(tr[i,20])} data0 {rel[i,2]:.1f} w2start {rel[i,3]:.1f} consdone {rel[i,5]:.1f}')
