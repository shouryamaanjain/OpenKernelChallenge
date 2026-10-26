import os, sys, torch, importlib.util
sys.path.insert(0, "/work/harness")
from run import load_module
m = load_module("/work/muse_decode_layer/sub_v106.py", "v106")
ext = m._load()
dev = "cuda"
torch.manual_seed(0)
for T in (3, 8, 16, 33, 128, 256):
    for nb in ((1024, 8192) if T <= 8 else (8192,)):
        a = torch.randn(T, nb, device=dev); s = torch.randn(T, 8192, device=dev)
        al = torch.rand(8192, device=dev); be = torch.rand(8192, device=dev); gn = torch.rand(8192, device=dev) + 0.5; gb = torch.rand(8192, device=dev) + 0.5
        s1a = torch.empty(T, 8192, device=dev); ha = torch.empty(T, 8192, device=dev, dtype=torch.bfloat16)
        s1b = torch.empty(T, 8192, device=dev); hb = torch.empty(T, 8192, device=dev, dtype=torch.bfloat16)
        mom = torch.zeros(256 * 4 + 4, device=dev)
        z = torch.zeros(0, device=dev)
        print("T", T, "nb", nb, "launch", flush=True)
        ext.boundary_mcx(a, gb, s, al, be, gn, s1a, ha, mom, 1e-8, 1e-5, 1, z)
        torch.cuda.synchronize()
        print("  done; mom after", float(mom.abs().sum()), flush=True)
        # reference: f' = a * gb (zero past nb); s1 = al*s + be*rms(f'); h = rms(s1)*gn
        fp = torch.zeros(T, 8192, device=dev); fp[:, :nb] = a * gb[:nb]
        rb = torch.rsqrt((fp * fp).mean(-1, keepdim=True) + 1e-8)
        ref = al * s + be * fp * rb
        rs = torch.rsqrt((ref * ref).mean(-1, keepdim=True) + 1e-5)
        href = (ref * rs * gn).to(torch.bfloat16)
        print(f"  s1 err {((s1a - ref).norm() / ref.norm()).item():.2e} h err {((ha.float() - href.float()).norm() / href.float().norm()).item():.2e}", flush=True)
