import sys, time, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('p19', '/work/muse_bf16_proj/probe/probe19.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
W = ref.generate_weights(ref.WEIGHTS_SEED)
t0 = time.time(); st = sub.prepare(W); torch.cuda.synchronize(); print(f"prepare total {time.time() - t0:.1f}s")
data = ref.generate_input(128, "router", seed=3); out = sub.kernel_fn(data, st); print(ref.check_implementation(data, out, W))
