import os, sys, importlib.util, torch
spec = importlib.util.spec_from_file_location("p", "/work/muse_bf16_proj/scratch/oproj/probe_ofkr16c.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
from torch.utils.cpp_extension import load_inline
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
wg = load_inline("h2p_ofkr_v6", cpp_sources=m._H2P_WG_CPP, cuda_sources=m._H2P_WG_SRC, functions=["cdr_set", "wgemm", "h2p_pred", "ofk", "ofkr"],
                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
ns = {"torch": torch}; exec(m._H2P_PY, ns)
dev = torch.device("cuda"); g = torch.Generator(device=dev).manual_seed(11)
zb = torch.empty(0, device=dev); N, K = 8192, 1024
W = (torch.randn((N, K), generator=g, device=dev) / 32.0).to(torch.bfloat16)
Wt = ns["_pack_tiles"](W.contiguous())
bad = 0; n = 0
for rep in range(10):
    for T, rs in ((9, (8, 12, 14)), (16, (8, 12, 14)), (17, (10, 12)), (32, (10, 12))):
        x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16)
        ref = x.float() @ W.float().t()
        for r in rs:
            for pc in (0, 2, 4):
                a = torch.full((T, N), float("nan"), device=dev)
                wg.ofkr(Wt, x, a, zb, pc | (512) | (r << 16)); torch.cuda.synchronize()
                e = ((a - ref).norm() / ref.norm()).item(); n += 1
                if not (e < 1e-5): bad += 1; print("BAD", T, r, pc, e, flush=True)
print("R-sweep instances: runs", n, "bad", bad, flush=True)
