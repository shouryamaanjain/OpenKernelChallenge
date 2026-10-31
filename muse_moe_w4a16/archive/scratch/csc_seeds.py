import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
from reference import generate_weights
def load(p, n):
    spec = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
A = load('/work/muse_moe_w4a16/sub_v165i.py', 'a')
X = load('/work/muse_moe_w4a16/var/ext/ext_alygg77_cx2.py', 'x')
I = 4096; dev = 'cuda'
ar8 = torch.arange(8, device=dev); mt1 = torch.arange(512, device=dev).view(512, 1)
rows13 = torch.cat([8 * mt1 + ar8, I + 8 * mt1 + ar8], dim=1)
rows2 = 16 * torch.arange(256, device=dev).view(256, 1) + torch.arange(16, device=dev)
rb = torch.arange(I // 8, device=dev); g = torch.arange(8, device=dev)
rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
for seed in (5252, 1, 777, 31337):
    W = generate_weights(seed, device=dev)
    okA, okX, mx = True, True, 0
    for e in range(32):
        for w, sf, rows in ((W["w13"][e], W["w13_sf"][e], rows13), (W["w2"][e], W["w2_sf"][e], rows2)):
            _, ok = A._csc_pack(A._repack(w, sf, rows)); okA &= ok
        _, ok1 = X._wgs_csc(X._wgs_copy(W["w13"][e], W["w13_sf"][e], X._kperm_rows(rowsA)))
        _, ok2 = X._wgs_csc(X._wgs_copy(W["w2"][e], W["w2_sf"][e], torch.arange(I, device=dev)))
        okX &= ok1 and ok2
    print(f"seed {seed}: A fits {okA}, W fits {okX}", flush=True)
    del W; torch.cuda.empty_cache()
