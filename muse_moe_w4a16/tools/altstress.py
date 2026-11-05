"""Alternate batch sizes / routings call after call (eager and graph-replayed), checking every output: stresses state
carried between calls (control counters, sentinel rows). usage: python tools/altstress.py sub.py [rounds]"""
import sys, importlib.util, torch, random
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 60
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
rng = random.Random(5)
sizes = [256, 1, 8, 257, 16, 128, 2, 33, 1, 64, 512, 3]
bad = 0
for r in range(rounds):
    bs = rng.choice(sizes)
    dist = rng.choice(['normal', 'normal', 'skewed'])
    d = ref.generate_input(bs=bs, sharding='ep8', seed=9000 + r, dist=dist, device='cuda')
    out = sub.kernel_fn(d, st); torch.cuda.synchronize()
    ok, msg = ref.check_implementation(d, out, w)
    if not ok or not torch.isfinite(out.float()).all():
        bad += 1
        print(f'round {r} bs {bs} {dist}: FAIL {msg}', flush=True)
# graph: capture one shape, replay with fresh routings of the same shape interleaved with eager calls of other shapes
d = ref.generate_input(bs=32, sharding='ep8', seed=1, device='cuda')
for _ in range(2): sub.kernel_fn(d, st)
torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): o = sub.kernel_fn(d, st)
for r in range(rounds):
    f = ref.generate_input(bs=32, sharding='ep8', seed=20000 + r, device='cuda')
    for k in ('hidden_states', 'topk_ids', 'topk_weights'): d[k].copy_(f[k])
    g.replay(); torch.cuda.synchronize()
    ok, msg = ref.check_implementation(d, o, w)
    if not ok:
        bad += 1; print(f'graph round {r}: FAIL {msg}', flush=True)
    if r % 3 == 0:  # an eager call of another shape in between (flips the copy parity)
        e = ref.generate_input(bs=rng.choice(sizes), sharding='ep8', seed=30000 + r, device='cuda')
        oe = sub.kernel_fn(e, st); torch.cuda.synchronize()
        ok, msg = ref.check_implementation(e, oe, w)
        if not ok:
            bad += 1; print(f'eager-between round {r}: FAIL {msg}', flush=True)
print(f'DONE altstress rounds {rounds}: bad {bad}', flush=True)
