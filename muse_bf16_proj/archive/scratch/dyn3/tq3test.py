import os, sys, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_router2')
from torch.utils.cpp_extension import load_inline
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
ext = load_inline('tq3_ab1', cpp_sources='void tq3_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t NW, int64_t ST, int64_t MODE, int64_t KS);',
                  cuda_sources=open('/work/muse_bf16_proj/scratch/dyn3/tq3.cu').read(), functions=['tq3_run'],
                  extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
from common2 import time_fns, report
VAR = [(16, 1, 1, 1), (16, 1, 0, 1), (16, 1, 1, 2), (16, 1, 0, 2), (16, 1, 6, 2), (16, 1, 7, 2), (8, 1, 1, 2), (8, 1, 0, 2), (8, 1, 6, 2), (8, 1, 7, 2)]
MN = {0: 'static', 1: 'stream', 6: 'static+pair', 7: 'static+pair+VE'}
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    N, K = 2304, 8192
    w = torch.randint(0, 255, (N * K * 3 // 2,), dtype=torch.uint8, device='cuda')
    x = torch.randn(K, device='cuda').to(torch.bfloat16)
    out = torch.empty(N, device='cuda', dtype=torch.bfloat16)
    esc = torch.full((N // 16 * 2 * 16 * 32,), 0xFFFFFFFF, dtype=torch.int64, device='cuda').to(torch.int32)
    ev = esc.view(-1, 32)
    sel = torch.rand(ev.shape[0], device='cuda') < 0.6      # ~60% of warps carry 2 records
    ev[sel, 0] = 37; ev[sel, 1] = 300
    named = [(f'{MN[v[2]]} NW{v[0]} KS{v[3]} ({N // 16 * v[3]} CTAs)', lambda v=v: ext.tq3_run(w, x, out, esc, *v)) for v in VAR]
    rows, tf = time_fns(named, reps=31, rounds=5)
    print('### qkv'); report(1, rows, tf)
