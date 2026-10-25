# run the wg4 kernel (pooler, m=128, NWG=2, S=4, dbuf) a few times for ncu
import os, sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
exec(open('/work/muse_bf16_proj/src/wgpy.py').read())
ext = load_inline("wg4test", cpp_sources="void wg4_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t KB, int64_t S, int64_t base, int64_t baseb, int64_t NT, int64_t NWG, int64_t router, int64_t abl, torch::Tensor dbg, int64_t SQa, int64_t dbuf);",
                  cuda_sources=open('/work/muse_bf16_proj/src/wg4.cu').read(), functions=["wg4_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
name = 'pooler'
comp = compress_nat(W[name]); S, KB, K, N = comp['S'], comp['KB'], comp['K'], comp['N']
un = wg_units(comp['units'], 2); esc = plan_wg4(S, KB, 2, 4, comp['rows'], comp['cols'], comp['hb']).cuda()
ws = torch.zeros(16 << 20, dtype=torch.float32, device='cuda'); cnt = torch.zeros(4096, dtype=torch.int32, device='cuda')
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
x = ref.generate_input(128, name, seed=11)['x']
out = torch.empty((128, N), dtype=torch.bfloat16, device='cuda')
for i in range(4):
    ext.wg4_run(un, x, out, esc, ws, cnt, KB, 4, comp['base'], comp['base'], 128, 2, 0, 0, nodbg, 1, 1)
torch.cuda.synchronize()
print("done")
