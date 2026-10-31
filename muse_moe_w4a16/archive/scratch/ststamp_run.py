"""Start-up stamps (slots 30-41) of the a8 build, local: median over CTAs/reps relative to the earliest slot-0 stamp.
usage (container): python scratch/ststamp_run.py scratch/sub_v180f_st.py"""
import sys, importlib.util, fcntl, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.EXTRA_FLAGS = sub.EXTRA_FLAGS + ['-DSTSTAMP', '-DTRACE_SMEM']
sub.TRACE = True
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
own = st['own']
mod = sub._module(1)  # bucket 8 build
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(256 << 20, dtype=torch.float32, device='cuda')
def diag(bs, counts):
    ids = torch.full((bs, 8), -1, dtype=torch.int64); fill = [0] * bs; start = 0
    for e, c in enumerate(counts):
        for i in range(c):
            t = (start + i) % bs; ids[t, fill[t]] = e; fill[t] += 1
        start += c
    for t in range(bs):
        nxt = 32 + (t * 7) % 200
        while fill[t] < 8: ids[t, fill[t]] = nxt; fill[t] += 1; nxt += 1
    g = torch.Generator().manual_seed(1)
    x = torch.randn((bs, 4096), generator=g).to(torch.bfloat16)
    wt = torch.rand((bs, 8), generator=g); wt = wt / wt.sum(-1, keepdim=True)
    return {"hidden_states": x.cuda(), "topk_ids": ids.to(torch.int32).cuda(), "topk_weights": wt.float().cuda(),
            "config": {"local_start": 0, "local_count": 32}}
shapes = {"d1x3": diag(1, [1, 1, 1]), "J8": ref.generate_input(bs=8, sharding='ep8', seed=20053, device='cuda'),
          "e16x1": diag(2, [1] * 16)}
names = {0: 'entry', 111: 'eTMA', 35: '-', 30: 'w0 sched in', 31: 'build_order done', 32: 'w0 sched out',
         33: 'w1 pairs in', 112: 'w1 pairs out', 1: 'routed (sync)', 41: 'producer in', 37: 'cons cp.wait',
         113: 'cloop', 38: 'unit0 barrier', 2: 'data0', 10: 'U0'}
for nm, d in shapes.items():
    rows = []
    for rep in range(5):
        flush.sum(); torch.cuda.synchronize()
        g = mod.get_trace(); g.zero_()
        sub.kernel_fn(d, st); torch.cuda.synchronize()
        tr = mod.get_trace().view(132, 128).cpu().long()
        t0 = int(tr[:, 0][tr[:, 0] > 0].min())
        rows.append((tr, t0))
    out = []
    for slot in (0, 111, 30, 31, 32, 33, 112, 1, 41, 37, 113, 38, 2, 10):
        vals = []
        for tr, t0 in rows:
            v = tr[:, slot]; v = v[v > t0 - 10]
            vals += ((v - t0).double() / 1000.0).tolist()
        if vals:
            vals.sort()
            out.append(f"{names.get(slot, slot)} {vals[len(vals) // 2]:.2f}")
    print(nm, ' | '.join(out), flush=True)
