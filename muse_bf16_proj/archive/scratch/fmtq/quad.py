import torch, math, itertools, collections
torch.manual_seed(0)
def stats(name, n, k):
    w = (torch.randn(n, k) / math.sqrt(k)).to(torch.bfloat16)
    u = w.view(torch.int16).to(torch.int32) & 0xffff
    he = (u >> 8) & 0x7f   # high byte without sign = exponent bits e7..e1
    he = he.flatten()
    vals, cnt = torch.unique(he, return_counts=True)
    p = cnt.double() / cnt.sum()
    H = -(p * p.log2()).sum().item()
    print(name, 'half-exp entropy', round(H, 3), 'top', [(int(v), round(float(q), 5)) for v, q in sorted(zip(vals.tolist(), p.tolist()), key=lambda t: -t[1])[:9]])
    for G, bits in ((2, 4), (2, 5), (3, 6), (3, 7), (4, 8), (4, 9), (4, 10), (5, 10), (5, 11), (6, 12), (8, 16)):
        m = he.numel() // G * G
        t = he[:m].view(-1, G)
        # encode tuple as integer
        key = torch.zeros(t.shape[0], dtype=torch.int64)
        for j in range(G):
            key = key * 128 + t[:, j].to(torch.int64)
        kv, kc = torch.unique(key, return_counts=True)
        kc = kc.sort(descending=True).values
        cov = kc[: 2 ** bits].sum().item() / t.shape[0]
        bpw = 8 + 1 + bits / G
        print(f'  G={G} code {bits:2d} bits: tuple coverage {cov:.6f}  escape/tuple {1-cov:.2e}  escape/weight {(1-cov)/G:.2e}  bits/weight {bpw:.3f}')
stats('pooler', 4096, 8192)
stats('o', 8192, 1024)
