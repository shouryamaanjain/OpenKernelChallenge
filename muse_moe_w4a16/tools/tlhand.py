"""W13 -> W2 handoff detail: per expert completion time vs per-CTA first W2 descriptor / readiness / rows (+ retries).
python tools/tlhand.py sub_traced.py bs seed"""
import sys, importlib.util, torch, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
if len(sys.argv) > 4: sub.EXTRA_FLAGS = sys.argv[4].split(',')
sub.TRACE = True
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
for bs in [int(x) for x in sys.argv[2].split(',')]:
    d = ref.generate_input(bs, 'ep8', int(sys.argv[3]), device='cuda')
    for _ in range(2): sub.kernel_fn(d, st)
    torch.cuda.synchronize(); flush.sum(); torch.cuda.synchronize()
    sub.kernel_fn(d, st); torch.cuda.synchronize()
    m = sub._module()
    tr = m.get_trace().view(132, 128).double(); dn = m.get_done().double()
    t0 = tr[:, 0].min()
    rel = (tr - t0) / 1000.0
    ids = d['topk_ids']; loc = ids[(ids >= 0) & (ids < 32)]
    cnt = torch.bincount(loc.long().flatten(), minlength=32)
    ex = [e for e in range(32) if cnt[e] > 0]
    print(f'bs {bs}: experts {ex} W13 complete at ' + ' '.join(f'{e}:{(dn[e]-t0)/1000:.1f}' for e in ex) +
          ' | W2 complete ' + ' '.join(f'{e}:{(dn[32+e]-t0)/1000:.1f}' for e in ex), flush=True)
    def q(k):
        c = rel[:, k]; c = c[(c > -1) & (c < 5000)]
        return f'{c.min():.1f}/{c.median():.1f}/{c.max():.1f}' if len(c) else '-'
    rt = tr[:, 53]; rt = rt[(rt > 0) & (rt < 1000)]
    print(f'   helper pf {q(54)} pfdone {q(55)} | first W2 unit: w2desc {q(3)} w2lb0 {q(50)} w2rdy {q(51)} w2rows {q(52)} | retries med {rt.median():.0f} max {rt.max():.0f} | data0 {q(2)} done {q(5)} end {q(7)}', flush=True)
