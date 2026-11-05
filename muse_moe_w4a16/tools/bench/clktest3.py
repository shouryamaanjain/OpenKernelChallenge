import os, re, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline
s = open('/work/muse_moe_w4a16/tools/lab_template.py').read()
src = re.search(r'CLK_SRC = r"""(.*?)"""', s, re.S).group(1)
cpp = re.search(r'CLK_CPP = "(.*?)"', s).group(1)
m = load_inline('clktest_z', cpp_sources=cpp, cuda_sources=src, functions=['alu', 'dram', 'aloop', 'tmas'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
buf = torch.ones(1 << 28, dtype=torch.float32, device='cuda')
o4 = torch.zeros(132 * 4 + 1 + 132, dtype=torch.int32, device='cuda')
for comp in (0, 1, 2, 3, 4, 5, 6):
    m.tmas(buf.view(torch.uint8), comp, 20000, o4); torch.cuda.synchronize()
    cg = o4[:132 * 4].view(132, 4).cpu().long() & 0xFFFFFFFF
    cyc = cg[:, 0] + (cg[:, 1] << 32); ns = cg[:, 2] + (cg[:, 3] << 32)
    units = (o4[132 * 4 + 1:].cpu().long() & 0xFFFFFFFF).double()
    print(comp, 'GHz', (cyc.double() / ns.double()).median().item(), 'TB/s', (units.sum() * 36864 / (ns.double().max() * 1e-9) / 1e12).item(), 'ns/unit', (ns.double() / units).median().item())
