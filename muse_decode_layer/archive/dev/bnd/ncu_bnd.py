import sys, importlib.util, torch
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); lay = importlib.util.module_from_spec(spec); spec.loader.exec_module(lay)
ext = lay._load()
dev = "cuda"; T = int(sys.argv[2])
a = torch.randn(T, 8192, device=dev); s = torch.randn(T, 8192, device=dev)
al = torch.rand(8192, device=dev); be = torch.rand(8192, device=dev); g = torch.rand(8192, device=dev) + 0.5
s1 = torch.empty(T, 8192, device=dev); h = torch.empty(T, 8192, device=dev, dtype=torch.bfloat16)
z = torch.zeros(0, device=dev)
flush = torch.empty(64 << 20, device=dev).fill_(1)
for _ in range(3):
    flush.sum(); ext.boundary1(a, s, al, be, g, s1, h)
    flush.sum(); ext.bnd4(a, a, 0, s, al, be, g, s1, h, 1e-8, 1e-5, z, 0)
torch.cuda.synchronize()
