import sys, json, importlib.util, torch, fcntl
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
    a = sub._module().get_abrk8().view(132, 8, 5).cpu().double()
    cnt = a[:, :, 4].clamp(min=1)
    names = ['wait', 'load_b', 'mma', 'post']
    for i, nm in enumerate(names):
        per = (a[:, :, i] / cnt).median(dim=0).values
        print(f'case {idx} {nm:6s} per warp (median over CTAs): ' + ' '.join(f'{v:6.0f}' for v in per.tolist()))
