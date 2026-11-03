"""Run a lab submission's prepare() locally after the baseline's prepare (the judge's first=baseline order)."""
import sys, time, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
spec = importlib.util.spec_from_file_location('baseline', '/work/muse_moe_w4a16/baseline.py'); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
bst = b.prepare(w); torch.cuda.synchronize(); print("baseline prepared", flush=True)
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
t0 = time.time(); st = sub.prepare(w); torch.cuda.synchronize(); print(f'prepare total {time.time() - t0:.0f}s', flush=True)
d = ref.generate_input(bs=16, sharding='ep8', seed=5, device='cuda')
print(ref.check_implementation(d, sub.kernel_fn(d, st), w))
