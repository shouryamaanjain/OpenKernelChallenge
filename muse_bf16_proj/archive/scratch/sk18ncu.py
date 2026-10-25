# one launch each of sk18 (G=128) and sk15 (G=128) for pooler m=1, L2 flushed before each; for ncu
import os, sys, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v20.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ext18 = load_inline("sk18ncu2", cpp_sources="void sk18_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, int64_t KB, int64_t S, int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router);",
                    cuda_sources=open('/work/muse_bf16_proj/src/sk18.cu').read(), functions=["sk18_run"],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
ext = sub._get_ext()
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
comp = sub.compress_bf16(W['pooler'])
S, KB = comp['S'], comp['KB']
rows, cols, hb, lb = comp['rows'].cpu(), comp['cols'].cpu(), comp['hb'].cpu(), comp['lb'].cpu()
G = 128
e15 = sub.plan_sk15(S, KB, G, rows, cols, hb, lb).cuda()
U = S * KB
begs = (torch.arange(G + 1, dtype=torch.int64) * U) // G
u = (rows // 16) * KB + cols // 64
cta = torch.searchsorted(begs, u, right=True) - 1
i = u - begs[cta]
e18 = sub._records(cta, i % 16, i // 16, rows, cols, hb, lb, G).cuda()
print('plans equal', torch.equal(e15, e18))
ws = torch.zeros(512 * 8 * 16, dtype=torch.int64, device='cuda')
x = ref.generate_input(1, 'pooler', seed=3)['x']
o = torch.empty((1, 4096), dtype=torch.bfloat16, device='cuda')
for it in range(3):
    FL.sum(); ext18.sk18_run(comp['units'], x, o, e18, ws, KB, S, comp['base'], comp['base'], G, 3, 5, 0)
    FL.sum(); ext.sk15_run(comp['units'], x, o, e15, KB, 2, comp['base'], comp['base'], G, 3, 2, 0, 0)
torch.cuda.synchronize()
