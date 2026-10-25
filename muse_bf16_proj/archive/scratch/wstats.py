import sys, math, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
W = ref.generate_weights(ref.WEIGHTS_SEED)
def entropy(counts):
    p = counts.double() / counts.sum()
    p = p[p > 0]
    return float(-(p * p.log2()).sum())
for name, w in W.items():
    if w.dtype == torch.bfloat16:
        u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        hb = (u >> 8) & 0xFF   # sign + exp[7:1]
        lb = u & 0xFF
        exp = (u >> 7) & 0xFF
        ch = torch.bincount(hb.flatten(), minlength=256)
        ce = torch.bincount(exp.flatten(), minlength=256)
        cl = torch.bincount(lb.flatten(), minlength=256)
        nz = (ch > 0).nonzero().flatten().tolist()
        print(name, tuple(w.shape), 'H(hb)=%.3f H(exp)=%.3f H(lb)=%.3f' % (entropy(ch), entropy(ce), entropy(cl)))
        # high byte values sorted by count
        order = torch.argsort(ch, descending=True)
        tot = ch.sum().item()
        cum = 0
        s = []
        for i, v in enumerate(order.tolist()[:20]):
            cum += ch[v].item()
            s.append('%02x:%.5f' % (v, 1 - cum / tot))
        print('   top hb (value: remaining mass after top-k):', ' '.join(s))
        e = (ce > 0).nonzero().flatten().tolist()
        print('   exp range', e[0], e[-1], 'counts low end', [ce[i].item() for i in e[:6]])
        # 8-value window of exp>>1 coverage (per sign)
        h7 = (exp >> 1)
        c7 = torch.bincount(h7.flatten(), minlength=128)
        best = max(range(0, 121), key=lambda b: c7[b:b+8].sum().item())
        print('   best exp>>1 window base', best, 'escapes', tot - c7[best:best+8].sum().item(), 'of', tot)
        best7 = max(range(0, 121), key=lambda b: c7[b:b+7].sum().item())
        print('   best 7-window base', best7, 'escapes', tot - c7[best7:best7+7].sum().item())
    else:
        u = w.contiguous().view(torch.int32)
        exp = (u >> 23) & 0xFF
        ce = torch.bincount(exp.flatten(), minlength=256)
        print(name, tuple(w.shape), 'fp32 H(exp)=%.3f' % entropy(ce))
        e = (ce > 0).nonzero().flatten().tolist()
        print('   exp range', e[0], e[-1])
        # hi/lo split stats
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        rec = hi.float() + lo.float()
        print('   hi+lo exact fraction', float((rec == w).float().mean()), 'max rel err', float(((rec - w).abs() / w.abs()).max()))
