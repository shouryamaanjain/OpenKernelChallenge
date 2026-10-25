import sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
W = ref.generate_weights(ref.WEIGHTS_SEED)
r = W['router']
hi = r.to(torch.bfloat16); lo = (r - hi.float()).to(torch.bfloat16)
for name, w in [('hi', hi), ('lo', lo)]:
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e7 = (u >> 8) & 0x7F
    c7 = torch.bincount(e7.flatten(), minlength=128)
    best = max(range(0, 121), key=lambda b: c7[b:b+8].sum().item())
    print(name, 'base', best, 'escapes', u.numel() - c7[best:best+8].sum().item(), 'of', u.numel(), 'nonzero e7 range', (c7>0).nonzero().flatten()[[0,-1]].tolist())
