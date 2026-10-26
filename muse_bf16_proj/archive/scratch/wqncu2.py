# one wq config (optionally an ablation), a few launches, for ncu: python3 wqncu2.py layer m NT NWG CL WS XS DP KQ [ABL]
import os, sys, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj'); sys.path.insert(0, '/work/muse_bf16_proj/scratch')
import reference as ref
from plan_wq import plan_wq
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v40.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
layer, m, NT, NWG, CL, WS, XS, DP, KQ = sys.argv[1], *[int(v) for v in sys.argv[2:10]]
ABL = int(sys.argv[10]) if len(sys.argv) > 10 else 0
pre = f'#define WQ_LIST(X) X({NT}, {NWG}, {CL}, {WS}, {XS}, {DP}, {KQ})\n'
if ABL:
    pre += f'#define WQ_ABL 1\n#define WQ_ABL_LIST(X) X({NT}, {NWG}, {CL}, {WS}, {XS}, {ABL}, {DP}, {KQ})\n'
src = pre + open('/work/muse_bf16_proj/src/wq.cu').read()
ext = load_inline(f"wqncu2_{NT}_{NWG}_{CL}_{WS}_{XS}_{DP}_{KQ}_{ABL}", cpp_sources="void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl);",
                  cuda_sources=src, functions=["wq_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-lineinfo"], extra_ldflags=["-lcuda"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
w = W[layer].contiguous(); n, K = w.shape
cn = sub.compress_nat(w); S, KB = cn["S"], cn["KB"]
un = sub.wg_units(cn["units"], NWG)
esc = plan_wq(S, KB, NWG, CL, cn["rows"], cn["cols"], cn["hb"], sub.nat_lane_elem, KQ).cuda()
x = torch.randn((m, K), device='cuda').to(torch.bfloat16)
o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
for i in range(4):
    FL.sum()
    ext.wq_run(un, x, o, esc, KB, cn["base"], NT, NWG, CL, WS, XS, nodbg, ABL | (DP << 16) | (KQ << 20))
torch.cuda.synchronize()
print("done", float((o.double() - x.double() @ w.double().t()).norm() / (x.double() @ w.double().t()).norm()))
