"""Scale-byte statistics of the judge weights (WEIGHTS_SEED): distinct E4M3 codes per expert, per row, per granule
(16 rows x 8 blocks), and how many groups fit a 16- or 32-code window (offset coding)."""
import sys, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
for name in ('w13_sf', 'w2_sf'):
    sf = w[name][:32].view(torch.uint8).long()  # [32, rows, K/16]
    E, R, B = sf.shape
    allv = torch.unique(sf)
    print(f"{name}: shape {tuple(sf.shape)}, distinct codes overall {allv.numel()}: {allv.tolist()}")
    h = torch.bincount(sf.flatten(), minlength=256).double(); p = h[h > 0] / h.sum()
    print(f"  entropy {-(p * p.log2()).sum().item():.2f} bits")
    per_e = [torch.unique(sf[e]).numel() for e in range(E)]
    print(f"  distinct per expert: min {min(per_e)} max {max(per_e)}")
    # per row-group of 8 consecutive blocks (one granule row), 16 rows x 8 blocks (granule)
    g8 = sf.view(E, R, B // 8, 8)
    rng8 = (g8.max(-1).values - g8.min(-1).values)
    print(f"  8-block groups: range<16 {(rng8 < 16).double().mean().item()*100:.3f}%  range<32 {(rng8 < 32).double().mean().item()*100:.4f}%  max {rng8.max().item()}")
    gr = sf.view(E, R // 16, 16, B // 8, 8).permute(0, 1, 3, 2, 4).reshape(E, R // 16, B // 8, 128)
    rngg = gr.max(-1).values - gr.min(-1).values
    print(f"  granules (16x8): range<16 {(rngg < 16).double().mean().item()*100:.3f}%  range<32 {(rngg < 32).double().mean().item()*100:.4f}%  max {rngg.max().item()}")
    rowr = sf.max(-1).values - sf.min(-1).values
    print(f"  rows: range<32 {(rowr < 32).double().mean().item()*100:.3f}% range<64 {(rowr<64).double().mean().item()*100:.3f}% max {rowr.max().item()}")
