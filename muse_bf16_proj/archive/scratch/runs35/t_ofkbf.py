import os, sys, importlib.util, torch
spec = importlib.util.spec_from_file_location("v187", "/work/muse_bf16_proj/scratch/runs35/sub_v187.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
e = m._ofk_ext()
g = torch.Generator(device="cuda").manual_seed(5)
W = (torch.randn((8192, 1024), generator=g, device="cuda") / 32).to(torch.bfloat16)
Wt = m._pack_tiles_o(W)
for T in (1, 3, 8, 9, 16, 24, 32):
    x = torch.randn((T, 1024), generator=g, device="cuda").to(torch.bfloat16)
    out = torch.empty((T, 8192), dtype=torch.bfloat16, device="cuda")
    e.ofk_run(Wt, x, out, 0); torch.cuda.synchronize()
    ref = x.double() @ W.double().t()
    print(T, float((out.double() - ref).norm() / ref.norm()))
