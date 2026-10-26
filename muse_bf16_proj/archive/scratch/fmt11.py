# escape rates of fixed-length exponent codes on the real weights: best window of 2^b consecutive full exponents
import sys, torch, math
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
W = ref.generate_weights(ref.WEIGHTS_SEED)
for name in ("qkv_gate", "o", "pooler", "unpooler", "router"):
    w = W[name]
    ws = [w.to(torch.bfloat16)] if name != "router" else [w.to(torch.bfloat16), (w - w.to(torch.bfloat16).float()).to(torch.bfloat16)]
    for wi, wb in enumerate(ws):
        u = wb.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        e = ((u >> 7) & 0xFF).flatten()
        h = torch.bincount(e, minlength=256).double()
        n = h.sum()
        p = h / n
        H = float(-(p[p > 0] * p[p > 0].log2()).sum())
        row = []
        for b in (2, 3, 4):
            L = 1 << b
            cov = max(float(h[s:s + L].sum()) for s in range(0, 256 - L + 1)) / n
            row.append(f"{b}-bit window covers {100*cov:.3f}% (esc {100*(1-cov):.3f}%)")
        # bits per weight: 1 sign + 7 mantissa + b + escapes * rec_bits
        tag = name + ("" if name != "router" else (" hi" if wi == 0 else " lo"))
        print(f"{tag:12s} exp entropy {H:.3f} bits | " + " | ".join(row), flush=True)
        for b, rb in ((3, 32), (3, 16), (4, 32)):
            L = 1 << b
            cov = max(float(h[s:s + L].sum()) for s in range(0, 256 - L + 1)) / n
            bits = 8 + b + (1 - cov) * rb
            print(f"    {b}-bit code + {rb}-bit escape records: {bits:.3f} bits/weight ({100 * (1 - bits / 12):+.2f}% vs 12)")
