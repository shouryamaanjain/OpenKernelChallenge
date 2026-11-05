import os, re, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline
s = open('/work/muse_moe_w4a16/tools/lab_template.py').read()
src = re.search(r'CLK_SRC = r"""(.*?)"""', s, re.S).group(1)
cpp = re.search(r'CLK_CPP = "(.*?)"', s).group(1)
m = load_inline('clktest_y', cpp_sources=cpp, cuda_sources=src, functions=['alu', 'dram', 'aloop'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
buf = torch.ones(1 << 28, dtype=torch.float32, device='cuda')
asrc = torch.randint(0, 255, (32 * 1152,), dtype=torch.uint8, device='cuda')
o3 = torch.zeros(132 * 4 + 4, dtype=torch.int32, device='cuda')
for mode, dct in ((0, 0), (1, 0), (2, 0), (0, 44)):
    m.aloop(asrc, buf.view(torch.uint8), mode, dct, 20000, o3); torch.cuda.synchronize()
    cg = o3[:132 * 4].view(132, 4).cpu().long() & 0xFFFFFFFF
    cyc = cg[:, 0] + (cg[:, 1] << 32); ns = cg[:, 2] + ((cg[:, 3] & 0x7FFFFFFF) << 32)
    gz = cyc.double() / ns.double()
    print(mode, dct, 'compute GHz', gz[dct:].median().item(), 'dram GHz', gz[:dct].median().item() if dct else '-', 'ms', ns.double().median().item() / 1e6)
