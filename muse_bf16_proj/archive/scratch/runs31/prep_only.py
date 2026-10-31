# Run a submission's prepare() once on the local GPU (diagnostic hooks print during prepare). usage: prep_only.py <sub.py>
import importlib.util, sys, time
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('p', sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
W = ref.generate_weights(ref.WEIGHTS_SEED)
t0 = time.time()
st = m.prepare(W)
print(f"prepare {time.time() - t0:.0f}s", flush=True)
