import os, sys, time, importlib.util
os.environ['D1PICK_DEBUG'] = '1'
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
t0 = time.time(); st = m.prepare(w); print('prepare s', round(time.time() - t0, 1), flush=True)
for rep in range(2):
    t1 = time.time(); s2 = m._d1k_pick_state(st['own']); print('pick again s', round(time.time() - t1, 2), flush=True)
