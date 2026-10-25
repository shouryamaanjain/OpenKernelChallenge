import sys, time, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('p21', '/work/muse_bf16_proj/probe/probe23.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
W = ref.generate_weights(ref.WEIGHTS_SEED)
t0 = time.time(); st = sub.prepare(W); torch.cuda.synchronize(); print(f"prepare total {time.time() - t0:.1f}s")
for layer, m in (("router", 128), ("pooler", 1), ("qkv_gate", 32)):
    data = ref.generate_input(m, layer, seed=3); out = sub.kernel_fn(data, st); print(layer, m, ref.check_implementation(data, out, W))
