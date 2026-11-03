"""List the GPU kernels / memsets one kernel_fn call launches per scored shape (torch.profiler)."""
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
from torch.profiler import profile, ProfilerActivity
for bs in (1, 8, 16, 32, 128, 256):
    d = ref.generate_input(bs, 'ep8', seed=777, device='cuda')
    sub.kernel_fn(d, st); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        sub.kernel_fn(d, st); torch.cuda.synchronize()
    names = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    print(f"bs{bs}: {len(names)} GPU ops: {[n[:60] for n in names]}", flush=True)
