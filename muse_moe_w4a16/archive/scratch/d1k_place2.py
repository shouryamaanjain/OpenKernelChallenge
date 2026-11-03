"""D1K on K copies of the A-path weights at different addresses: spread and stability of the placement effect.
Two passes over the same copies (rotation order), judge-like bs-1 routings, cold L2 before every replay."""
import sys, statistics, importlib.util, torch, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16'); sys.path.insert(0, '/work/muse_moe_w4a16/dev')
import reference as R, d1k
spec = importlib.util.spec_from_file_location('sub', 'sub_v277.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = R.generate_weights(R.WEIGHTS_SEED)
st = sub.prepare(w)
own = st['own']
del st['ext']  # free the W path's copies
torch.cuda.empty_cache()
mod = d1k.build(list(sub._D1K_FLAGS))
K = int(sys.argv[1]) if len(sys.argv) > 1 else 6
copies = [own]
pads = []
for k in range(1, K):
    pads.append(torch.empty((k * 7 + 3) << 20, dtype=torch.uint8, device='cuda'))  # vary the next base address
    o = dict(own); o['w1'] = own['w1'].clone(); o['w2'] = own['w2'].clone()
    copies.append(o)
print('bases:', [hex(c['w1'].data_ptr()) for c in copies], flush=True)
d0 = R.generate_input(1, 'ep8', seed=1)
sx, sid, stw = d0['hidden_states'].clone(), d0['topk_ids'].clone(), d0['topk_weights'].clone()
data = {'hidden_states': sx, 'topk_ids': sid, 'topk_weights': stw, 'config': d0['config']}
sts = [d1k.make_state(c, 'cuda') for c in copies]
gs = []
for c, s in zip(copies, sts):
    d1k.run(mod, data, c, s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        d1k.run(mod, data, c, s)
    gs.append(g)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for ps in range(2):
    res = [[] for _ in range(K)]
    for i in range(150):
        d = R.generate_input(1, 'ep8', seed=41000 + i)
        sx.copy_(d['hidden_states']); sid.copy_(d['topk_ids']); stw.copy_(d['topk_weights'])
        E = int(((d['topk_ids'] >= 0) & (d['topk_ids'] < 32)).sum())
        if E != 2:
            continue
        order = list(range(K)); order = order[i % K:] + order[:i % K]
        for k in order:
            flush.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[k].replay(); b.record(); torch.cuda.synchronize()
            res[k].append(a.elapsed_time(b) * 1e3)
    m = [statistics.median(r) for r in res]
    print(f"pass {ps} (E=2, n {len(res[0])}): " + " | ".join(f"c{k} {v:.2f}" for k, v in enumerate(m)) + f" | spread {(max(m) / min(m) - 1) * 100:.1f}%", flush=True)
