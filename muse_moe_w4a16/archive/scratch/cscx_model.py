import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
from reference import generate_weights, WEIGHTS_SEED
spec = importlib.util.spec_from_file_location("ext", "/work/muse_moe_w4a16/var/ext/ext_alygg77_cx.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
W = generate_weights(WEIGHTS_SEED, device="cuda")
I = 4096; dev = "cuda"
rb = torch.arange(I // 8, device=dev); g = torch.arange(8, device=dev)
rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
cw = m._wgs_copy(W["w13"][0], W["w13_sf"][0], m._kperm_rows(rowsA))  # one expert
cs, ok = m._wgs_csc(cw)
print("ok", ok)
n = cw.numel() // 36864
orig = cw.view(n, 4, 9216)[:, :, 8192:].reshape(n, 4096)  # [stage][q][warp][lane][8 B] scale bytes
cs = cs.view(n, 35072)
# emulate the expander
nib = cs[:, 32768:34816].view(n, 16, 32, 4).to(torch.int32)   # [stage][w16][lane][byte]
x = (nib & 0xF) + 0x68
y = ((nib >> 4) & 0xF) + 0x68
exp = torch.stack([x, y], dim=3).view(n, 4096).clone()   # [w16][lane][word][byte]
exb = cs[:, 34816:35072].to(torch.int32)
cnt = exb[:, 0] | (exb[:, 1] << 8)
ent = exb[:, 16:].view(n, 120, 2); ent = ent[:, :, 0] | (ent[:, :, 1] << 8)
bad = 0
for s in range(min(n, 200)):
    for i in range(int(cnt[s])):
        e = int(ent[s, i]); pos = e & 4095
        exp[s, pos] = ((8 + (e >> 12)) << 3) | (int(exp[s, pos]) & 7)
eq = torch.equal(exp[:200].to(torch.uint8), orig[:200])
print("expanded == orig (200 stages):", eq, "mismatches", int((exp[:200].to(torch.uint8) != orig[:200]).sum()))
d = (exp[:200].to(torch.uint8) != orig[:200]).nonzero()[:5]
for s, p in d.tolist():
    print(s, p, hex(int(exp[s, p])), hex(int(orig[s, p])))
