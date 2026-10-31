import os, sys, statistics, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_router2')
from torch.utils.cpp_extension import load_inline
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
src = open('/work/muse_bf16_proj/scratch/dyn/dyn.cu').read()
ext = load_inline('dyn_ab4', cpp_sources='void dyn_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NW, int64_t ST, int64_t MODE);',
                  cuda_sources=src, functions=['dyn_run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
from common2 import graph, time_fns, report
shapes = {'pooler': (4096, 8192), 'qkv': (2304, 8192), 'o': (8192, 1024)}
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    for name, (N, K) in shapes.items():
        w = torch.randint(0, 255, (N * K * 3 // 2,), dtype=torch.uint8, device='cuda')
        x = torch.randn(K, device='cuda').to(torch.bfloat16)
        out = torch.empty(N, device='cuda', dtype=torch.bfloat16)
        named = []
        for (nw, st_, md) in [(16, 1, 2), (16, 1, 0), (16, 1, 1), (16, 1, 3), (16, 1, 4), (8, 1, 3), (8, 1, 4), (32, 1, 3), (32, 1, 4), (32, 1, 0), (32, 1, 1), (8, 2, 0)]:
            if (K // 64) % nw: continue
            nm = f'{ {0: "static", 1: "dynamic", 2: "stream", 3: "dyn-NE", 4: "static-NE"}[md]} NW{nw} ST{st_}'
            named.append((nm, lambda nw=nw, st_=st_, md=md: ext.dyn_run(w, x, out, nw, st_, md)))
        rows, tf = time_fns(named, reps=31, rounds=5)
        print(f'### {name} N={N} K={K} ({N * K * 1.5 / 1e6:.1f} MB)')
        report(1, rows, tf)
