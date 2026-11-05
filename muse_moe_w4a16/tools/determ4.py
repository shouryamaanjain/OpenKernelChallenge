import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda'); st = sub.prepare(w)
d = ref.generate_input(bs=128, sharding='ep8', seed=3, device='cuda')
ids = d['topk_ids'] - d['config']['local_start']
print('token 110 routes (slot: local expert):', [(k, int(e)) for k, e in enumerate(ids[110].tolist()) if 0 <= e < 32])
o0 = sub.kernel_fn(d, st).float().clone(); torch.cuda.synchronize()
s0 = sub._module().get_dz().clone()
for r in range(80):
    o = sub.kernel_fn(d, st).float(); torch.cuda.synchronize()
    sx = sub._module().get_dz()
    if not torch.equal(o, o0):
        dz = (sx[0] != s0[0]).sum(1).tolist(); di = (sx[1] != s0[1]).sum(1).tolist()
        print(f'run {r}: out differs; z elements differing per slot {dz}; inter elements differing per slot {di}')
