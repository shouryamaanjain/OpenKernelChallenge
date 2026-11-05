"""Correctness of a submission with extra compile flags (all buckets): python tools/flagcheck.py sub.py 'FLAGS' bs,bs,..."""
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.EXTRA_FLAGS = sys.argv[2].split()
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
ok_all = 0; n = 0
for dist in ('normal', 'skewed'):
    for bs in [int(b) for b in sys.argv[3].split(',')]:
        for seed in range(3):
            d = ref.generate_input(bs=bs, sharding='ep8', seed=5000 + 31 * seed + bs, dist=dist, device='cuda')
            for rep in range(2):
                out = sub.kernel_fn(d, st); torch.cuda.synchronize()
                ok, msg = ref.check_implementation(d, out, w)
                n += 1; ok_all += ok
                if not ok: print('FAIL', dist, bs, seed, rep, msg)
print(f'{sys.argv[2]}: {ok_all}/{n} pass')
