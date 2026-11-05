"""Feature pattern of a nondeterministic row: python tools/determ3.py sub.py bs seed token reps"""
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda'); st = sub.prepare(w)
d = ref.generate_input(bs=int(sys.argv[2]), sharding='ep8', seed=int(sys.argv[3]), device='cuda')
t = int(sys.argv[4])
ref_out = ref.reference(d, w) if hasattr(ref, 'reference') else None
o0 = sub.kernel_fn(d, st).float().clone(); torch.cuda.synchronize()
for r in range(int(sys.argv[5])):
    o = sub.kernel_fn(d, st).float(); torch.cuda.synchronize()
    diff = (o[t] - o0[t]).abs()
    nz = torch.nonzero(diff > 0).flatten()
    if nz.numel():
        f = nz.tolist()
        print(f'run {r}: {len(f)} features differ, first {f[:8]}, last {f[-4:]}, max |diff| {diff.max().item():.3e}, row norm {o0[t].norm().item():.3e}')
        blocks = sorted(set(x // 16 for x in f))
        print('   16-row blocks:', blocks[:20], '...' if len(blocks) > 20 else '')
