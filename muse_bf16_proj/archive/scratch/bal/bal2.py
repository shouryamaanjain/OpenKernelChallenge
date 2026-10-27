# isolate the crashing configuration of probe/sw_bal1.py (run one (matrix, code) per process)
import os, sys, math, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
spec = importlib.util.spec_from_file_location('pb', '/work/muse_bf16_proj/probe/sw_bal1.py'); pb = importlib.util.module_from_spec(spec); spec.loader.exec_module(pb)
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ext = load_inline("bal1p", cpp_sources="void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);",
                  cuda_sources=pb.RD_SRC, functions=["rd_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_NO_LEGACY", "-DD9_LAYOUT", "-DRD_ER4", "-DRD_ESR=16"], verbose=False)
dev = 'cuda'
which, code, m = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
g = torch.Generator(device=dev).manual_seed(11)
import reference as ref
if which == "qkv":
    w = ref.generate_weights(ref.WEIGHTS_SEED)["qkv_gate"]
else:
    n_, k_ = (2048, 9216) if which == "s9" else (2048, 8192)
    w = (torch.randn((n_, k_), generator=g, device=dev) / math.sqrt(k_)).to(torch.bfloat16)
comp = pb.compress_bf16(w.contiguous())
S, KB = comp["S"], comp["KB"]; WK, CS = 16, 1; KU = KB // WK
units = comp["units"].view(S, 1, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous().to(dev)
esc = pb.plan_rd_ve(S, KB, WK, CS, comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()).to(dev)
rec_ = esc.contiguous().view(torch.uint8).view(units.shape[1], 64)
uvei = torch.cat([torch.cat([units[0], rec_], dim=1).flatten(), units[1:].flatten()]).contiguous()
vei = (code >> 33) & 1
x = torch.randn((m, w.shape[1]), generator=g, device=dev).to(torch.bfloat16)
out = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device=dev)
ext.rd_run(uvei if vei else units, x, out, esc, KB, comp["base"] | ((64 << 8) if vei else 0), 1, 1, 16, 1, 1, code)
torch.cuda.synchronize()
refo = x.double() @ w.double().t()
print(which, code, m, "err", float((out.double() - refo).norm() / refo.norm()))
