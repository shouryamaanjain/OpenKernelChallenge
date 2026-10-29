# run a probe's prepare() locally (container): python run_probe_local.py <probe.py>
import importlib.util, sys, time
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('probe', sys.argv[1]); P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
W = ref.generate_weights(ref.WEIGHTS_SEED)
t = time.time()
P.prepare(W)
print(f"prepare {time.time() - t:.0f}s")
