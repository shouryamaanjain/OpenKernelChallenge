import os, sys, importlib.util, torch
spec = importlib.util.spec_from_file_location("p", "/work/muse_bf16_proj/scratch/oproj/probe_ofkr8b.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
from torch.utils.cpp_extension import load_inline
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
wg = load_inline("h2p_ofkr_v4", cpp_sources=m._H2P_WG_CPP, cuda_sources=m._H2P_WG_SRC, functions=["cdr_set", "wgemm", "h2p_pred", "ofk", "ofkr"],
                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
ns = {"torch": torch}; exec(m._H2P_PY, ns)
dev = torch.device("cuda"); g = torch.Generator(device=dev).manual_seed(99)
zb = torch.empty(0, device=dev); N, K = 8192, 1024
Ws = [(torch.randn((N, K), generator=g, device=dev) / 32.0).to(torch.bfloat16) for _ in range(2)]
Wt = [ns["_pack_tiles"](W.contiguous()) for W in Ws]
fails = {}
for rep in range(12):
    print("rep", rep, flush=True)
    for T in (1, 3, 8, 9, 12, 16, 17, 24, 32):
        x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16)
        ref = x.float() @ Ws[1].float().t()
        for pc in (0, 2, 4, 512 | 2, 512, 512 | 4):
            a = torch.full((T, N), float("nan"), device=dev)
            wg.ofkr(Wt[1], x, a, zb, pc); torch.cuda.synchronize()
            e = ((a - ref).norm() / ref.norm()).item()
            if not (e < 1e-5):
                key = (T, pc); fails[key] = fails.get(key, 0) + 1
                if fails[key] == 1:
                    bad_rows = ((a - ref).abs().amax(0) > 1e-2).nonzero().flatten()
                    print("FAIL", T, pc, e, "nan" if torch.isnan(a).any().item() else "", "bad cols", bad_rows[:8].tolist(), len(bad_rows), flush=True)
print("fails", fails)
