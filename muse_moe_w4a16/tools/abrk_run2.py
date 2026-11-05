"""A-unit cycle breakdown per case (warp 0 / warp 7): full wait, load_b, decode+mma, post; cold replay."""
import sys, json, importlib.util, torch, fcntl, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TRACE = True
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for idx in [int(i) for i in sys.argv[2].split(',')]:
    d = ref.generate_input(**cases['benchmarks'][idx], device='cuda')
    for _ in range(2): sub.kernel_fn(d, st)
    flush.sum(); torch.cuda.synchronize()
    sub.kernel_fn(d, st); torch.cuda.synchronize()
    tr = sub._module().get_trace().view(132, -1).cpu().long()
    for wv, off in (('w0', 64), ('w7', 69)):
        cnt = tr[:, off + 4].float()
        ok = cnt > 0
        vals = [(tr[ok, off + i].float() / cnt[ok]).median().item() for i in range(4)]
        print(f"case {idx} {wv}: per unit cycles: wait {vals[0]:6.0f}  load_b {vals[1]:5.0f}  mma {vals[2]:6.0f}  post {vals[3]:5.0f}  | units/CTA {cnt[ok].median().item():.0f}")
        if wv == 'w0':
            ex = [(tr[ok, 64 + i].float() / cnt[ok]).median().item() for i in range(10, 15)]
            print(f"   post split: empty-arrive {ex[0]:5.0f}  pempty-wait {ex[1]:5.0f}  sts+pfull {ex[2]:5.0f} | load_b phase0 {ex[3]:5.0f} phase1 {ex[4]:5.0f}")
