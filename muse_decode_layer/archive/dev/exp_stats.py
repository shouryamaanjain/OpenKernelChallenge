import sys, math, torch
sys.path.insert(0, "/work/muse_decode_layer")
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
for name in ["qkv_gate", "o", "pooler", "unpooler"]:
    t = w[name].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e = (t >> 7) & 0xFF                      # biased exponent
    eh = e >> 1                              # e[7:1]
    n = t.numel()
    hist = torch.bincount(e.flatten(), minlength=256).cpu()
    p = hist.double() / n
    H = -(p[p > 0] * torch.log2(p[p > 0])).sum().item()
    # best window of 8 consecutive e[7:1] values (= 16 binades aligned to even exponents)
    hh = torch.bincount(eh.flatten(), minlength=128).cpu()
    best = max(range(0, 121), key=lambda b: int(hh[b:b + 8].sum()))
    cov = int(hh[best:best + 8].sum())
    # best unaligned 16-binade window of e
    bestu = max(range(0, 241), key=lambda b: int(hist[b:b + 16].sum()))
    covu = int(hist[bestu:bestu + 16].sum())
    zeros = int((t & 0x7FFF == 0).sum())
    print(f"{name:9s} {tuple(w[name].shape)} n {n} | exp entropy {H:.3f} bits | e range {int(e.min())}..{int(e.max())} | "
          f"aligned window e[7:1] {best}..{best+7}: exceptions {n - cov} ({(n - cov) / n:.2e}) | unaligned e {bestu}..{bestu+15}: exc {n - covu} | zeros {zeros}")
r = w["router"].contiguous()
hi = r.to(torch.bfloat16); lo = (r - hi.float()).to(torch.bfloat16)
for nm, t0 in (("router_hi", hi), ("router_lo", lo)):
    t = t0.view(torch.int16).to(torch.int32) & 0xFFFF
    e = (t >> 7) & 0xFF; eh = e >> 1; n = t.numel()
    hh = torch.bincount(eh.flatten(), minlength=128).cpu()
    best = max(range(0, 121), key=lambda b: int(hh[b:b + 8].sum()))
    print(f"{nm:9s} n {n} e range {int(e.min())}..{int(e.max())} exceptions {n - int(hh[best:best + 8].sum())}")
