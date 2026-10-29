import torch, math, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from torch.utils.cpp_extension import load
import vlenc, rvtest_lib
root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ext = load(name="rv_ext", sources=[f"{root}/src/rv.cu"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"])
N, K, m = 4096, 8192, 1
torch.manual_seed(0)
w = (torch.randn(N, K, device='cuda') / math.sqrt(K)).to(torch.bfloat16)
x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
out = torch.empty(m, N, dtype=torch.bfloat16, device='cuda')
WK, ST, SPC = [int(v) for v in os.environ.get("CFG", "16,1,1").split(',')]
KU = K // 64 // WK
enc = vlenc.encode(w, WK)
d9, base4 = rvtest_lib.d9_units(w, WK)
fmt = int(os.environ.get("FMT", "0"))
wt = enc['units'] if fmt == 0 else d9
flush = torch.empty(512 << 20, dtype=torch.uint8, device='cuda')
for r in range(3):
    flush.view(torch.int64).sum()
    ext.rv_run(fmt, 1, WK, KU, ST, SPC, wt, enc['eregion'], enc['lut'], x, out, enc['EB'] // 4, base4)
torch.cuda.synchronize()
