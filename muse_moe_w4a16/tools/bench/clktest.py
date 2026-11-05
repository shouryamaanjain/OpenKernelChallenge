import os, re, fcntl, time
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline
s = open('/work/muse_moe_w4a16/tools/lab_template.py').read()
src = re.search(r'CLK_SRC = r"""(.*?)"""', s, re.S).group(1)
cpp = re.search(r'CLK_CPP = "(.*?)"', s).group(1)
m = load_inline('clktest_x', cpp_sources=cpp, cuda_sources=src, functions=['alu', 'dram'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
buf = torch.ones(1 << 28, dtype=torch.float32, device='cuda')
o2 = torch.zeros(132 * 4 + 4, dtype=torch.int32, device='cuda')
m.dram(buf.view(torch.uint8), o2, 20); torch.cuda.synchronize()
cg = o2[:132 * 4].view(132, 4).cpu().long() & 0xFFFFFFFF
cyc = cg[:, 0] + (cg[:, 1] << 32); ns = cg[:, 2] + (cg[:, 3] << 32)
print('dram GHz', (cyc.double() / ns.double()).median().item(), 'TB/s', 20 * (1 << 30) / (ns.double().max().item() * 1e-9) / 1e12)
