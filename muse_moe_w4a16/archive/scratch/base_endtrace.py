"""Base (v180f a8 build, traced) d1 timeline: data0 / U0 / consumer done / combine slots, min/med/max over CTAs.
usage (container): python scratch/base_endtrace.py sub_v180f.py"""
import sys, importlib.util, fcntl, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.EXTRA_FLAGS = sub.EXTRA_FLAGS + ['-DTRACE_SMEM']
sub.TRACE = True
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
mod = sub._module(1)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(256 << 20, dtype=torch.float32, device='cuda')
def find(E):
    for s in range(30000, 31000):
        d = ref.generate_input(1, 'ep8', seed=s, device='cuda')
        ids = d['topk_ids'].flatten()
        if int(((ids >= 0) & (ids < 32)).sum()) == E:
            return d
names = {0: 'entry', 111: 'eTMA', 2: 'data0', 10: 'U0', 5: 'cons done', 126: 'comb start', 127: 'z loaded', 6: 'comb end'}
for E in (2, 3):
    d = find(E)
    rows = []
    for rep in range(5):
        flush.sum(); torch.cuda.synchronize()
        g = mod.get_trace(); g.zero_()
        sub.kernel_fn(d, st); torch.cuda.synchronize()
        tr = mod.get_trace().view(132, 128).cpu().long()
        t0 = int(tr[:, 0][tr[:, 0] > 0].min())
        rows.append((tr, t0))
    out = []
    for slot, nm in names.items():
        mins, meds, maxs = [], [], []
        for tr, t0 in rows:
            v = tr[:, slot]; v = v[v > t0 - 10]
            if len(v) == 0: continue
            u = (v - t0).double() / 1000.0
            mins.append(u.min().item()); meds.append(u.median().item()); maxs.append(u.max().item())
        if meds:
            mins.sort(); meds.sort(); maxs.sort()
            out.append(f"{nm} {mins[len(mins)//2]:.2f}/{meds[len(meds)//2]:.2f}/{maxs[len(maxs)//2]:.2f}")
    print(f"base E={E}: " + " | ".join(out), flush=True)
