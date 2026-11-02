# Count the GPU kernels one kernel_fn call launches per scored shape (torch.profiler), after prepare().
import importlib.util, sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
from torch.profiler import profile, ProfilerActivity
for layer in ("qkv_gate", "o", "pooler", "unpooler", "router"):
    for m in (1, 8, 16, 32, 128, 256):
        data = ref.generate_input(m, layer, seed=1)
        out = M.kernel_fn(data, st); torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            out = M.kernel_fn(data, st); torch.cuda.synchronize()
        ks = [e.name for e in prof.events() if e.device_type.name == 'CUDA']
        print(f"{layer:9s} m={m:<4d} kernels {len(ks)}: {[k[:40] for k in ks]}", flush=True)
