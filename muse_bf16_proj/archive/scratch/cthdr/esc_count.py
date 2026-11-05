import sys, math, torch
L = open("/work/muse_decode_layer/sub_final56.py").read()
p0 = L.index("def _pack_tiles(w):"); p1 = L.index("def _residual_coefficients(gate):", p0)
ns = {"torch": torch}; exec(L[p0:p1], ns)
dev = "cuda"; g = torch.Generator(device=dev).manual_seed(3)
H, D = 8192, 4096
pooler = (torch.randn((D, H), generator=g, device=dev) / math.sqrt(H)).to(torch.bfloat16)
mean = torch.randn((H,), generator=g, device=dev)
w = 0.045 * torch.randn((256, H), generator=g, device=dev)
align = 0.07 * torch.randn((256, 1), generator=g, device=dev)
router = (w + align * mean[None, :] / math.sqrt(H)).float()
hi = router.to(torch.bfloat16); lo = (router - hi.float()).to(torch.bfloat16)
W = torch.cat([pooler, hi, lo], 0).contiguous()
tiles, eo, es = ns["_ct_compress"](W)
n = int(eo[-1].item())
rows = es[:n, 0].long()
print("total escapes", n, "pooler rows", int((rows < D).sum()), "router hi", int(((rows >= D) & (rows < D + 256)).sum()), "router lo", int((rows >= D + 256).sum()))
# o-proj / qkv / unpooler style Gaussian matrices for comparison
for name, (N, K) in {"o": (8192, 1024), "unpooler": (8192, 4096), "qkv": (2304, 8192)}.items():
    M = (torch.randn((N, K), generator=g, device=dev) / math.sqrt(K)).to(torch.bfloat16)
    _, eo2, _ = ns["_ct_compress"](M)
    print(name, "escapes", int(eo2[-1].item()))
