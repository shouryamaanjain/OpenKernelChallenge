"""First vs later A-unit durations per CTA (cold instruction fetch), and kernel start->routed->data0 on a flushed replay."""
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
for warm in (False, True):
    if not warm: flush.sum()
    torch.cuda.synchronize()
    sub.kernel_fn(d, st); torch.cuda.synchronize()
    tr = sub._module().get_trace().view(132, -1).cpu().long()
    t0 = int(tr[:, 0].min())
    f1, f2, f3, dz = [], [], [], []
    for b in range(132):
        if int(tr[b, 12]) > 0:
            f1.append((int(tr[b, 10]) - int(tr[b, 2])) / 1e3); f2.append((int(tr[b, 11]) - int(tr[b, 10])) / 1e3); f3.append((int(tr[b, 12]) - int(tr[b, 11])) / 1e3)
            dz.append((int(tr[b, 2]) - t0) / 1e3)
    q = lambda v: f'{min(v):.2f}/{statistics.median(v):.2f}/{max(v):.2f}'
    print(f"{'warm' if warm else 'cold'}: data0 {q(dz)} | unit1 {q(f1)} unit2 {q(f2)} unit3 {q(f3)}")
