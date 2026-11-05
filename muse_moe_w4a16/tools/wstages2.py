"""v20-style per-stage W timeline: wait start (70+2st), weights ready (71+2st); token-tile wait inferred as the part of
'compute' above the median compute. Prints a full stage sequence for a few CTAs."""
import sys, json, importlib.util, torch, fcntl, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TRACE = True
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
d = ref.generate_input(**cases['benchmarks'][int(sys.argv[2])], device='cuda')
for _ in range(2): sub.kernel_fn(d, st)
torch.cuda.synchronize()
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush.sum(); torch.cuda.synchronize()
sub.kernel_fn(d, st); torch.cuda.synchronize()
fcntl.flock(lk, fcntl.LOCK_UN)
tr = sub._module().get_trace().view(132, 128).cpu().long()
shown = 0
for b in range(132):
    if int(tr[b, 71]) <= 0: continue
    seq = []
    for s in range(23):
        ws, dr, ws2 = int(tr[b, 70 + 2 * s]), int(tr[b, 71 + 2 * s]), int(tr[b, 72 + 2 * s])
        if ws <= 0 or dr <= 0 or ws2 <= 0: break
        seq.append(f'{(dr - ws) / 1000:.2f}+{(ws2 - dr) / 1000:.2f}')
    if seq and shown < 6:
        print(f'CTA {b:3d} nv {int(tr[b, 117])}: ' + ' '.join(seq)); shown += 1
print('loader first W stage: desc seen -> ready-check done -> B-ring wait done -> consumer B ready (us, rel. to desc seen)')
for b in range(132):
    t106, t107, t108, t109, t105, t71 = (int(tr[b, i]) for i in (106, 107, 108, 109, 105, 71))
    if t106 > 0 and b < 40:
        print(f'CTA {b:3d}: ready-check {(t107 - t106) / 1000:6.2f}  bwait {(t109 - t108) / 1000:6.2f}  B ready +{(t105 - t106) / 1000:6.2f}  weights ready(st0) {(t71 - t106) / 1000:6.2f}')
