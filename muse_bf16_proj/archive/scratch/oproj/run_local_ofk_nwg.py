import os, sys, torch, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ov_src import SRC, CPP, PK
from torch.utils.cpp_extension import load_inline
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
OFK = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ofk.cu")).read()
LAY = open("/work/muse_decode_layer/sub_final56.py").read()
_a = LAY.index("DEV void tma_3d(uint32_t dst"); _b = LAY.index("template <int TN, int S, bool MS = false, bool XU = false, int XM = 0>", _a)
src = SRC + "\n" + LAY[_a:_b] + "\n" + OFK
cpp = CPP + "void ofk(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, torch::Tensor zbuf, int64_t pcap);\n"
wg = load_inline("ofk_local_v3", cpp_sources=cpp, cuda_sources=src, functions=["cdr_set", "wgemm", "h2p_pred", "ofk"],
                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
ns = {"torch": torch}; exec(PK, ns)
dev = torch.device("cuda"); g = torch.Generator(device=dev).manual_seed(99)
zb = torch.empty(0, device=dev); N, K = 8192, 1024
Ws = [(torch.randn((N, K), generator=g, device=dev) / 32.0).to(torch.bfloat16) for _ in range(4)]
Wt = [ns["_pack_tiles"](W.contiguous()) for W in Ws]
bad = 0
for T in (1, 2, 5, 8, 9, 15, 16, 17, 31, 32):
    x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16)
    for pc in (0, 2, 4, 7, 15, 512, 514, 516, 519):
        a = torch.full((T, N), float("nan"), device=dev)
        wg.ofk(Wt[1], x, a, zb, pc); torch.cuda.synchronize()
        ref = x.float() @ Ws[1].float().t()
        e = ((a - ref).norm() / ref.norm()).item()
        if not (e < 1e-5): bad += 1
        if pc == 0: print(f"T={T} pcap={pc} relerr {e:.2e}", flush=True)
print("bad", bad, flush=True)
if bad: sys.exit(1)
sys.exit(0)
