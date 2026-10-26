# measurement only: the public entry's router m=128 kernel (MIT, NathenFernandes/muse-bf16-proj) vs our router
# candidates, graph replays with a cold L2 (same method as our tuner: numbers include the graph launch overhead)
import os, sys, statistics, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
src = open('/work/muse_bf16_proj/scratch/rw/rw_128_public.cu').read()
src += r'''
#include <ATen/cuda/CUDAContext.h>
int64_t rw_run(torch::Tensor w, torch::Tensor x, torch::Tensor out) {
  return rwdl_128_launch(0, (int64_t)w.data_ptr(), (int64_t)x.data_ptr(), (int64_t)out.data_ptr(), (int)x.size(0),
                         (int64_t)at::cuda::getCurrentCUDAStream().stream(), 0);
}
'''
rtc_src = open('/work/muse_bf16_proj/src/rtc.cu').read()
ext2 = load_inline("rtcm1", cpp_sources="void rtc_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t STG, int64_t CS);",
                   cuda_sources=rtc_src, functions=["rtc_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"])
ext3 = load_inline("rtc2t3", cpp_sources="void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);",
                   cuda_sources=open('/work/muse_bf16_proj/src/rtc2.cu').read(), functions=["rtc2_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"])
ext = load_inline("rwpub1", cpp_sources="int64_t rw_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);", cuda_sources=src,
                  functions=["rw_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"])
W = ref.generate_weights(ref.WEIGHTS_SEED)
r = W["router"].float().cuda()
hi = r.to(torch.bfloat16); lo = (r - hi.float()).to(torch.bfloat16)
# public layout: [4 expert groups][128 k-blocks][hi 64 rows | lo 64 rows][64 k]
pk = torch.stack([hi.view(4, 64, 128, 64).permute(0, 2, 1, 3), lo.view(4, 64, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous()
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=45):
    ev = [[] for _ in gs]
    for rr in range(reps):
        for i in (range(len(gs)) if rr % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
for m in (32, 16, 8):
    x = ref.generate_input(m, "router", seed=7)["x"].cuda()
    out = torch.empty((m, 256), dtype=torch.float32, device='cuda')
    rc = ext.rw_run(pk, x, out); torch.cuda.synchronize()
    refo = x.double() @ r.double().t()
    err = float((out.double() - refo).norm() / refo.norm())
    gs, names = [graph(lambda: ext.rw_run(pk, x, out))], ["public"]
    hic, loc = hi.contiguous(), lo.contiguous()
    for cfg in ((32, 16, 4, 64), (32, 16, 8, 64), (32, 8, 8, 64), (16, 16, 4, 64), (16, 8, 8, 64), (64, 8, 8, 64)):
        o3 = torch.empty((m, 256), dtype=torch.float32, device='cuda')
        ext3.rtc2_run(pk, x, o3, *cfg); torch.cuda.synchronize()
        e3 = float((o3.double() - refo).norm() / refo.norm())
        gs.append(graph(lambda o3=o3, cfg=cfg: ext3.rtc2_run(pk, x, o3, *cfg))); names.append(f"rtc2{cfg} err={e3:.1e}")
    for cfg in ((64, 8, 8),):
        o2 = torch.empty((m, 256), dtype=torch.float32, device='cuda')
        ext2.rtc_run(hic, loc, x, o2, *cfg); torch.cuda.synchronize()
        e2 = float((o2.double() - refo).norm() / refo.norm())
        gs.append(graph(lambda o2=o2, cfg=cfg: ext2.rtc_run(hic, loc, x, o2, *cfg))); names.append(f"rtc{cfg} err={e2:.1e}")
    import fcntl
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = [tg(gs + [gfix]) for _ in range(3)]
    tf = statistics.median(rr[-1] for rr in res)
    print(f"m={m} public err={err:.1e} | " + " | ".join(f"{nm} {statistics.median(rr[i] for rr in res):.2f} ({statistics.median(rr[i] for rr in res) - tf:.2f})" for i, nm in enumerate(names)), flush=True)
