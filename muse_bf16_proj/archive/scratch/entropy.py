import sys, math, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
W = ref.generate_weights(ref.WEIGHTS_SEED)
def H(counts):
    p = counts.double() / counts.sum(); p = p[p > 0]
    return float(-(p * p.log2()).sum())
for name in ("qkv_gate", "pooler", "o", "unpooler"):
    u = W[name].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hb, lb = u >> 8, u & 0xFF
    e8 = (u >> 7) & 0xFF   # full exponent
    sign = hb >> 7
    e7 = hb & 0x7F
    cnt_e8 = torch.bincount(e8.flatten(), minlength=256).cpu()
    cnt_e7 = torch.bincount(e7.flatten(), minlength=128).cpu()
    cnt_hb = torch.bincount(hb.flatten(), minlength=256).cpu()
    cnt_lb = torch.bincount(lb.flatten(), minlength=256).cpu()
    mant = u & 0x7F
    cnt_m = torch.bincount(mant.flatten(), minlength=128).cpu()
    tot = H(cnt_e8) + 1 + H(cnt_m)
    top = torch.argsort(cnt_e8, descending=True)[:10]
    frac = (cnt_e8[top].double() / cnt_e8.sum()).tolist()
    print(f"{name}: H(exp8)={H(cnt_e8):.3f} H(sign)=1 H(mant7)={H(cnt_m):.3f} -> {tot:.3f} bits/weight; H(hb)={H(cnt_hb):.3f} H(lb)={H(cnt_lb):.3f}")
    print("   top exponents:", [(int(t), round(f, 4)) for t, f in zip(top.tolist(), frac)])
    # coverage of best windows of w consecutive full exponents
    c = cnt_e8.double() / cnt_e8.sum()
    for w in (4, 8, 16):
        best = max(float(c[b:b + w].sum()) for b in range(256 - w))
        print(f"   best window of {w} exponents covers {best:.6f} (escape rate {1 - best:.2e})")
