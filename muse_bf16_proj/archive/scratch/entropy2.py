import torch, math, sys
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
W = ref.generate_weights(ref.WEIGHTS_SEED)
for name in ("pooler", "qkv_gate", "o", "unpooler"):
    w = W[name].contiguous().view(torch.int16).flatten().cuda()
    hb = ((w >> 8) & 0xFF).long()          # sign + 7 exponent MSBs
    pair = hb & 0x7F
    cnt = torch.bincount(pair, minlength=128).double()
    p = cnt / cnt.sum()
    H = float(-(p[p > 0] * p[p > 0].log2()).sum())
    order = torch.argsort(p, descending=True)
    cum = torch.cumsum(p[order], 0)
    # best contiguous windows of 2^b pair values
    res = []
    for b in (1, 2, 3):
        n = 1 << b
        best = max(float(p[i:i + n].sum()) for i in range(0, 128 - n))
        res.append(f"b={b}: window covers {best:.6f} (esc {1 - best:.2e})")
    full = torch.bincount((w.long() & 0xFFFF), minlength=65536).double(); pf = full / full.sum()
    Hf = float(-(pf[pf > 0] * pf[pf > 0].log2()).sum())
    print(f"{name}: H(pair)={H:.3f} bits, H(full bf16)={Hf:.3f}; top pair probs {[round(float(v), 4) for v in p[order][:8]]}; " + "; ".join(res))
