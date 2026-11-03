import os, sys, importlib.util, torch
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import reference as ref
from torch.profiler import profile, ProfilerActivity
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
spec = importlib.util.spec_from_file_location("gs", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import fcntl
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = m.prepare(w)
m._attn_mod().attn_set_gsig = lambda *a: None   # NO poll in the attention (diagnostic)
d = ref.generate_input(batch=1, ctx=80000, layer="sliding", seed=5, q_len=1, spread="fixed", dist="soft", page=1)
for _ in range(3):
    m.kernel_fn(d, st)
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(3):
        m.kernel_fn(d, st)
    torch.cuda.synchronize()
ev = sorted([e for e in prof.events() if e.device_type.name == "CUDA"], key=lambda e: e.time_range.start)
t0 = ev[-1].time_range.start
# print the last replay's first 6 kernels
seq = ev[-12:]
base = seq[0].time_range.start
for e in seq:
    print(f"{e.name[:40]:40s} start {e.time_range.start - base:8.2f} end {e.time_range.end - base:8.2f}")
