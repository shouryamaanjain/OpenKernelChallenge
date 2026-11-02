import sys, math, torch
sys.path.insert(0, "/work/muse_decode_layer")
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
for name in ("qkv_gate", "o", "pooler", "unpooler"):
    t = w[name].contiguous().view(torch.int16)
    u = t.to(torch.int32) & 0xFFFF
    e = (u >> 7) & 0xFF
    n = e.numel()
    h = torch.bincount(e.flatten(), minlength=256).double()
    p = h / n
    ent = -(p[p > 0] * p[p > 0].log2()).sum().item()
    nz = (h > 0).nonzero().flatten().tolist()
    # best 15-wide window (codes 1..15) + escape code 0
    best = None
    for b in range(0, 256 - 15):
        cov = h[b:b + 15].sum().item()
        if best is None or cov > best[1]:
            best = (b, cov)
    b, cov = best
    esc = (n - cov) / n
    # also 16-wide (if escape stored elsewhere)
    cov16 = max(h[bb:bb + 16].sum().item() for bb in range(0, 240))
    print(f"{name:9s} {tuple(w[name].shape)} exp entropy {ent:.3f} bits, exps {nz[0]}..{nz[-1]} ({len(nz)} used), "
          f"15-window base {b}: escapes {esc:.2e} ({int(n - cov)} of {n}); 16-window esc {(n - cov16) / n:.2e}")
    # escapes per tile (64 rows x 128 cols)
    R, C = w[name].shape
    E = e.view(R // 64, 64, C // 128, 128).permute(0, 2, 1, 3).reshape(-1, 64 * 128)
    escm = ((E < b) | (E >= b + 15))
    per = escm.sum(1)
    print(f"          tiles 64x128: {E.shape[0]}, with >=1 escape {(per > 0).float().mean().item():.3f}, max per tile {per.max().item()}, zeros {(u & 0x7FFF == 0).sum().item()}")
