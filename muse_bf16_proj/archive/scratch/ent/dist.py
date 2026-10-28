import sys, math, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
W = ref.generate_weights(ref.WEIGHTS_SEED)
for name in ("qkv_gate", "o", "pooler", "unpooler"):
    w = W[name]
    u = w.view(torch.int16).to(torch.int32) & 0xFFFF
    e = (u >> 7) & 0xFF
    c = torch.bincount(e.flatten(), minlength=256).double(); p = c / c.sum()
    nz = [(i, float(p[i])) for i in range(256) if p[i] > 0]
    nz.sort(key=lambda t: -t[1])
    print(name, "K", w.shape[1], "exp probs (sorted):", " ".join(f"{i}:{q:.4f}" for i, q in nz[:12]))
    cum = 0
    for j, (i, q) in enumerate(nz[:10]):
        cum += q
        print(f"   top{j+1} cum {cum:.5f}", end="")
    print()
