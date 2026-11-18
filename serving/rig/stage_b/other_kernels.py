"""Per-kernel-name GPU time of the op's non-expert kernels (token grouping, gathers, scatter) at T = 16384."""
import sys, numpy as np, torch
from torch.profiler import ProfilerActivity, profile
sys.path.insert(0, "/work/serving/rig/stage_b")
from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E
T = 16384
routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
rng = np.random.default_rng(0)
s0 = int(rng.integers(0, routes.shape[0] - T)); li = int(rng.integers(1, 61))
win = np.asarray(routes[s0:s0 + T, li, :]).astype(np.int64)
ids = torch.from_numpy((win - 32 * 4) % 256).to("cuda", torch.int32).contiguous()
x = torch.randn((T, 4096), device="cuda", dtype=torch.bfloat16)
w = torch.rand((T, 8), device="cuda")
out = torch.randn_like(x)
def other():
    order = E._group_tokens_by_local_experts(ids, 0)
    h = x.index_select(0, order); i2 = ids.index_select(0, order); w2 = w.index_select(0, order)
    return torch.empty_like(out).index_copy_(0, order, out)
for _ in range(3): other()
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(20): other()
    torch.cuda.synchronize()
agg = {}
for ev in prof.events():
    if ev.device_type == torch.autograd.DeviceType.CUDA:
        agg[ev.name[:90]] = agg.get(ev.name[:90], 0) + ev.time_range.elapsed_us() / 20
for k, v in sorted(agg.items(), key=lambda kv: -kv[1]): print(f"{v:8.1f} us  {k}")
print(f"{sum(agg.values()):8.1f} us total per call")
