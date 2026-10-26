# distribution of e7 = (bf16 high byte & 0x7f) = exponent >> 1 and the escape rates of joint fixed-length codes
import torch, math, sys
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
W = ref.generate_weights(ref.WEIGHTS_SEED, device='cpu')
for name in ("pooler", "qkv_gate", "unpooler", "o"):
    w = W[name].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e7 = ((w >> 8) & 0x7F).flatten()
    cnt = torch.bincount(e7, minlength=128).double()
    p = cnt / cnt.sum()
    H = float(-(p[p > 0] * p[p > 0].log2()).sum())
    top = torch.argsort(p, descending=True)
    cum = torch.cumsum(p[top], 0)
    print(f"{name}: H(e7) = {H:.3f} bits; top e7 {top[:6].tolist()} p {[round(float(v), 4) for v in p[top[:6]]]}; cover top1..8 {[round(float(v), 5) for v in cum[:8]]}")
    # joint codes over groups of G e7 values: code with 2^b entries (one reserved for escape)
    for G, b in ((2, 3), (2, 4), (2, 5), (3, 5), (3, 6), (4, 6), (4, 7), (4, 8)):
        n = e7.numel() // G * G
        grp = e7[:n].view(-1, G)
        key = torch.zeros(grp.shape[0], dtype=torch.int64)
        for i in range(G): key = key * 128 + grp[:, i].long()
        u, c = torch.unique(key, return_counts=True)
        c = c.sort(descending=True).values.double()
        cover = float(c[:2 ** b - 1].sum() / c.sum())
        esc = 1 - cover
        bits = 8 + b / G   # low byte + code
        print(f"   G={G} b={b}: {bits:.3f} bits/weight before escapes, escape groups {100 * esc:.3f}%")
