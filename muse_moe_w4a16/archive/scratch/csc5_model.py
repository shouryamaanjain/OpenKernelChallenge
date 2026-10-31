import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
from reference import generate_weights, WEIGHTS_SEED
spec = importlib.util.spec_from_file_location("ext", "/work/muse_moe_w4a16/var/ext/ext_alygg77_c5.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
W = generate_weights(WEIGHTS_SEED, device="cuda")
I = 4096; dev = "cuda"
rb = torch.arange(I // 8, device=dev); g = torch.arange(8, device=dev)
rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
for e in (0, 5):
    cw = m._wgs_copy(W["w13"][e], W["w13_sf"][e], m._kperm_rows(rowsA))
    cs, ok = m._wgs_csc5(cw)
    n = cw.numel() // 36864
    orig = cw.view(n, 4, 9216)[:, :, 8192:].reshape(n, 16, 32, 8).to(torch.int32)  # [stage][w16][lane][8 B]
    cs = cs.view(n, 35392)
    nb = cs[:, 32768:34816].view(n, 16, 32, 4).to(torch.int32)
    xb = cs[:, 34816:35328].view(n, 16, 32).to(torch.int32)
    lo = (nb & 15) | (((xb.unsqueeze(-1) >> torch.arange(4, device=dev)) & 1) << 4) | 0x60
    hi = ((nb >> 4) & 15) | (((xb.unsqueeze(-1) >> (4 + torch.arange(4, device=dev))) & 1) << 4) | 0x60
    dec = torch.cat([lo, hi], dim=3)  # [stage][w16][lane][8]
    exb = cs[:, 35328:35392].to(torch.int32)
    hdr = exb[:, :17]
    ent = exb[:, 32:].view(n, 16, 2); ent = ent[:, :, 0] | (ent[:, :, 1] << 8)
    nexc = 0
    for s in range(n):
        for w in range(16):
            for i in range(int(hdr[s, w]), int(hdr[s, w + 1])):
                en = int(ent[s, i]); pos = en & 255
                dec[s, w, pos // 8, pos % 8] = 0x40 + (en >> 8); nexc += 1
    print("expert", e, "fits", ok, "exceptions", nexc, "exact", torch.equal(dec, orig))
