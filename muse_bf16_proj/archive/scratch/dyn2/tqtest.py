import os, sys, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_router2')
from torch.utils.cpp_extension import load_inline
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
ext = load_inline('tq_ab1', cpp_sources='void tq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NW, int64_t ST, int64_t MODE, int64_t KS);',
                  cuda_sources=open('/work/muse_bf16_proj/scratch/dyn2/tq.cu').read(), functions=['tq_run'],
                  extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
from common2 import time_fns, report
VAR = [(16, 1, 1, 1), (16, 1, 0, 1), (16, 1, 2, 1), (16, 1, 3, 1), (16, 1, 4, 1), (16, 1, 5, 1), (16, 2, 0, 1), (16, 2, 1, 1),
       (8, 1, 0, 2), (8, 1, 1, 2), (8, 1, 2, 2), (8, 2, 0, 2), (16, 1, 0, 2), (16, 1, 2, 2), (8, 2, 0, 1), (8, 2, 2, 1)]
MN = {0: 'static', 1: 'stream', 2: 'NE', 3: 'no-mma', 4: 'no-decode', 5: 'no-x'}
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    for name, (N, K) in {'qkv': (2304, 8192), 'pooler': (4096, 8192), 'o': (8192, 1024)}.items():
        w = torch.randint(0, 255, (N * K * 3 // 2,), dtype=torch.uint8, device='cuda')
        x = torch.randn(K, device='cuda').to(torch.bfloat16)
        out = torch.empty(N, device='cuda', dtype=torch.bfloat16)
        named = [(f'{MN[v[2]]} NW{v[0]} ST{v[1]} KS{v[3]} ({N // 16 * v[3]} CTAs)', lambda v=v: ext.tq_run(w, x, out, *v)) for v in VAR if (K // 64) % (v[0] * v[3]) == 0]
        rows, tf = time_fns(named, reps=31, rounds=5)
        print(f'### {name}'); report(1, rows, tf)
