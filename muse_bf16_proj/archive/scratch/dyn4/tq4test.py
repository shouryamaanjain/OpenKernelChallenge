import os, sys, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_router2')
from torch.utils.cpp_extension import load_inline
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
ext = load_inline('tq4_ab2', cpp_sources='void tq4_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t NW, int64_t MODE, int64_t FULL, int64_t MINB);',
                  cuda_sources=open('/work/muse_bf16_proj/scratch/dyn4/tq4.cu').read(), functions=['tq4_run'],
                  extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-Xptxas', '-v'], verbose=False)
from common2 import time_fns, report
VAR = [(16, 1, 0, 3), (16, 0, 0, 3), (16, 7, 0, 3), (8, 0, 0, 6), (8, 7, 0, 6), (16, 0, 1, 1), (16, 1, 1, 1), (16, 7, 1, 1), (16, 0, 0, 1)]
MN = {0: 'static', 1: 'stream', 7: 'static+VE'}
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    for name, (N, K) in {'qkv': (2304, 8192), 'pooler': (4096, 8192)}.items():
        w = torch.randint(0, 255, (N * K * 3 // 2,), dtype=torch.uint8, device='cuda')
        x = torch.randn(K, device='cuda').to(torch.bfloat16)
        out = torch.empty(N, device='cuda', dtype=torch.bfloat16)
        esc = torch.full((N // 8 * 32 * 32,), -1, dtype=torch.int32, device='cuda')
        ev = esc.view(-1, 32); sel = torch.rand(ev.shape[0], device='cuda') < 0.6; ev[sel, 0] = 37; ev[sel, 1] = 300
        named = [(f'{MN[v[1]]} {"full 16-row" if v[2] else "half 8-row"} NW{v[0]} MINB{v[3]} ({N // (16 if v[2] else 8)} CTAs)', lambda v=v: ext.tq4_run(w, x, out, esc, *v)) for v in VAR]
        rows, tf = time_fns(named, reps=31, rounds=5)
        print(f'### {name}'); report(1, rows, tf)
