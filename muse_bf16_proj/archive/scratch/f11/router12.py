# 12-bit format escape rates for the router's BF16 hi / lo split
import sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
W = ref.generate_weights(ref.WEIGHTS_SEED)["router"].float()
hi = W.to(torch.bfloat16); lo = (W - hi.float()).to(torch.bfloat16)
for name, t in (("hi", hi), ("lo", lo)):
    u = t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e7 = (u >> 8) & 0x7F
    cnt = torch.bincount(e7.flatten(), minlength=128).cpu()
    for wbits, wn in ((3, 8), (4, 16)):
        best = max(range(129 - wn), key=lambda b: int(cnt[b:b + wn].sum()))
        cov = int(cnt[best:best + wn].sum()) / t.numel()
        print(f"{name}: {wbits}-bit window coverage {cov * 100:.4f}% -> escapes {(1 - cov) * 100:.4f}% ({(1 - cov) * t.numel():.0f} of {t.numel()})")
    zeros = int((t == 0).sum()); print(f"{name}: exact zeros {zeros}")
