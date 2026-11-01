import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w); torch.cuda.synchronize()
from torch.profiler import profile, ProfilerActivity
for bs in (1, 8, 16, 32, 128, 256):
    d = ref.generate_input(bs, 'ep8', seed=4242 + bs, device='cuda')
    for _ in range(2): sub.kernel_fn(d, st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = sub.kernel_fn(d, st)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        g.replay(); torch.cuda.synchronize()
    names = [e.name for e in prof.events() if e.device_type.name == 'CUDA']
    print(f"bs {bs}: {len(names)} GPU ops: " + " | ".join(n[:60] for n in names), flush=True)
