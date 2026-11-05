"""Run-to-run determinism: python tools/determ.py sub.py bs seed reps"""
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda'); st = sub.prepare(w)
d = ref.generate_input(bs=int(sys.argv[2]), sharding='ep8', seed=int(sys.argv[3]), device='cuda')
o0 = sub.kernel_fn(d, st).float().clone(); torch.cuda.synchronize()
mx, nd = 0.0, 0
for r in range(int(sys.argv[4])):
    o = sub.kernel_fn(d, st).float(); torch.cuda.synchronize()
    e = float((o - o0).norm() / o0.norm())
    if e > 0: nd += 1
    mx = max(mx, e)
print(f'{sys.argv[1]} bs {sys.argv[2]}: runs differing from the first: {nd}/{sys.argv[4]}, max rel diff {mx:.2e}')
