import sys, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
for name in ('w13_sf', 'w2_sf'):
    sf = w[name][:32].view(torch.uint8).long()
    r = [(sf[e].max() - sf[e].min()).item() for e in range(32)]
    print(name, 'per-expert range min', min(r), 'max', max(r), 'min code', sf.min().item(), 'max code', sf.max().item())
