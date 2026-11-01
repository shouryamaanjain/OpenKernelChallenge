import sys, time, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
t0 = time.time()
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
print('weights', time.time() - t0, flush=True)
st = sub.prepare(w); torch.cuda.synchronize()
print('prepare', time.time() - t0, flush=True)
for bs in (int(a) for a in sys.argv[2:]):
    d = ref.generate_input(bs, 'ep8', seed=1000 + bs, device='cuda')
    t1 = time.time()
    out = sub.kernel_fn(d, st); torch.cuda.synchronize()
    ok, msg = ref.check_implementation(d, out, w)
    print('bs', bs, ok, msg, f'{time.time() - t1:.2f}s', flush=True)
