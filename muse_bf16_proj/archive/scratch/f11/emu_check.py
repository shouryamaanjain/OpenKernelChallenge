import sys, torch
sys.path.insert(0, '/work/muse_bf16_proj'); sys.path.insert(0, '/work/muse_bf16_proj/scratch/f11')
import reference as ref
from f11 import compress11, emulate, plan_rd11
W = ref.generate_weights(ref.WEIGHTS_SEED)
for name in ("o", "qkv_gate", "pooler", "unpooler"):
    w = W[name]
    c = compress11(w)
    v = emulate(c)
    ok = torch.equal(v.view(torch.int16), w.cpu().view(torch.int16))
    nb = c["units"].numel() + 2 * c["rows"].numel()
    print(name, "base", c["base"], "escapes", c["rows"].numel(), f"{100*c['rows'].numel()/w.numel():.3f}%", "lossless", ok,
          f"bits/weight {8*nb/w.numel():.3f}")
    blk, rs = plan_rd11(c["S"], c["KB"], 8 if name != "o" else 4, 1, 1, c["rows"], c["cols"], c["e7"], c["base"])
    print("   plan rs", rs, "blocks", tuple(blk.shape), "max units cnt", int(blk[:, :16].max()))
