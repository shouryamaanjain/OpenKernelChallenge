# agent_router4: graph cost of a zeroing node before the main kernel (plain vs PDL), main = 8.4 MB stream over 128 CTAs
import sys
sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_router4')
from common4 import *
ext = build('ar4_pdl', open(HERE + '/pdl/pdl.cu').read(), "void pdl_run(torch::Tensor src, torch::Tensor out, int64_t G, int64_t per4, int64_t mode);", ['pdl_run'])
src = torch.randn(8 << 20, device='cuda')   # 32 MB
out = torch.zeros(8192, device='cuda')
for MB in (8, 2):
    per4 = (MB << 20) // 16 // 128
    named = [(f'{MB}MB main only', lambda: ext.pdl_run(src, out, 128, per4, 0)),
             (f'{MB}MB zero + main', lambda: ext.pdl_run(src, out, 128, per4, 1)),
             (f'{MB}MB zero + main PDL', lambda: ext.pdl_run(src, out, 128, per4, 2))]
    rows, tf = time_fns(named, reps=31, rounds=5)
    report(f'{MB} MB stream', rows, tf)
