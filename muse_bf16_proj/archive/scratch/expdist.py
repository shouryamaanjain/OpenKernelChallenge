import torch, math
torch.manual_seed(0)
for K, N in ((8192, 4096), (4096, 8192), (1024, 8192), (8192, 2304)):
    w = (torch.randn(N, K) / math.sqrt(K)).to(torch.bfloat16)
    b = w.view(torch.int16).to(torch.int32) & 0xFFFF
    e = (b >> 7) & 0xFF
    eh = e >> 1
    vals, cnt = torch.unique(eh, return_counts=True)
    p = cnt.double() / cnt.sum()
    H = -(p * p.log2()).sum().item()
    ve, ce = torch.unique(e, return_counts=True)
    pe = ce.double() / ce.sum()
    He = -(pe * pe.log2()).sum().item()
    order = torch.argsort(p, descending=True)
    top = [(int(vals[i]), round(float(p[i]), 4)) for i in order[:8]]
    def cov(width):
        best = 0
        for s in range(int(vals.min()), int(vals.max()) + 1):
            m = ((eh >= s) & (eh < s + width)).double().mean().item()
            best = max(best, m)
        return best
    print(f"K={K}: H(exp>>1)={H:.3f} H(exp)={He:.3f}  cov2={cov(2):.4f} cov3={cov(3):.4f} cov4={cov(4):.5f} cov5={cov(5):.5f} cov6={cov(6):.6f} cov8={cov(8):.6f}")
    print("   top:", top)
