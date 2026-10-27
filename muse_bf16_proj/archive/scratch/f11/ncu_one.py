# one cold launch of rd o m=1 for ncu: kind 12 (escape patching) or 12ne (none, diagnostic); usage: ncu_one.py <code>
import os, sys, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v72.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
code = int(sys.argv[1])
CPP = "void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);"
src = f"#define RD_XLIST RDX(1, 2, 8, 1, 2, {code})\n" + open('/work/muse_bf16_proj/src/rd.cu').read()
ext = load_inline(f"ncu1_{code}", cpp_sources=CPP, cuda_sources=src, functions=["rd_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_ER4", "-DRD_ESR=16", "-DD9_LAYOUT", "-DRD_NO_LEGACY", "-lineinfo"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
w = W["o"]; n, k = w.shape
comp = sub.compress_bf16(w.contiguous())
S, KB = n // 16, comp["KB"]
WK, CS, KU = 8, 1, 2
ust = comp["units"][:S].view(S, 1, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()
pr = sub.plan_rd(S, KB, WK, CS, comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu(), 1)[:, :, 0]
esc = pr[:, :16].contiguous().cuda()
x = ref.generate_input(1, "o", seed=7)["x"]
o = torch.empty((1, n), dtype=torch.bfloat16, device='cuda')
for _ in range(3):
    ext.rd_run(ust, x, o, esc, KB, comp["base"], 1, 2, 8, 1, 1, code)
torch.cuda.synchronize()
