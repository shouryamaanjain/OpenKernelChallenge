"""Run one diag routing (all local experts with the same token count) of a submission once under the profiler.
usage: python tools/ncu_diag.py sub.py bs count ['extra flags']"""
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
path, bs, cnt = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
spec = importlib.util.spec_from_file_location('sub', path); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
if len(sys.argv) > 4: sub.EXTRA_FLAGS = sys.argv[4].split()
counts = [cnt] * 32
ids = torch.full((bs, 8), -1, dtype=torch.int64)
fill = [0] * bs
start = 0
for e, c in enumerate(counts):
    for i in range(c):
        t = (start + i) % bs
        ids[t, fill[t]] = e
        fill[t] += 1
    start += c
for t in range(bs):
    nxt = 32 + (t * 7) % 200
    while fill[t] < 8:
        ids[t, fill[t]] = nxt; fill[t] += 1; nxt += 1
g = torch.Generator().manual_seed(1)
x = torch.randn((bs, 4096), generator=g).to(torch.bfloat16)
w = torch.rand((bs, 8), generator=g); w = w / w.sum(-1, keepdim=True)
d = {"hidden_states": x.cuda(), "topk_ids": ids.to(torch.int32).cuda(), "topk_weights": w.float().cuda(),
     "config": {"local_start": 0, "local_count": 32}}
wts = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(wts)
flush = torch.empty(64 << 20, dtype=torch.float32, device='cuda')
for _ in range(3):
    sub.kernel_fn(d, st)
torch.cuda.synchronize()
flush.fill_(1.0); torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
sub.kernel_fn(d, st)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
print("done")
