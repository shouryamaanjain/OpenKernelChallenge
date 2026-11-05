import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda'); st = sub.prepare(w)
d = ref.generate_input(bs=128, sharding='ep8', seed=3, device='cuda')
o0 = sub.kernel_fn(d, st).float().clone(); torch.cuda.synchronize()
s0 = sub._module().get_dz().clone()
for r in range(120):
    o = sub.kernel_fn(d, st).float(); torch.cuda.synchronize()
    sx = sub._module().get_dz(); mi = sub._module().get_mi().cpu()
    if not torch.equal(o, o0):
        a = s0[1][7].view(torch.bfloat16).float(); b = sx[1][7].view(torch.bfloat16).float()
        mts = sorted(set(i // 8 for i in torch.nonzero(a != b).flatten().tolist()))
        print(f'run {r}: bad m-tiles {mts}:', [(mt, mi[mt].tolist()) for mt in mts], '| neighbours', [(mt, mi[mt].tolist()) for mt in [mts[0] - 1, mts[0] + 1]] if mts else '')
