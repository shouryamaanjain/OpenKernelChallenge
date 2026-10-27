import sys, torch
sys.path.insert(0, '/work/muse_bf16_proj'); sys.path.insert(0, '/work/muse_bf16_proj/scratch/f11')
import reference as ref
from f11 import compress11, emulate
W = ref.generate_weights(ref.WEIGHTS_SEED)
for name in ("unpooler", "o", "pooler"):
    for sh in (False, True):
        c = compress11(W[name], shift=sh)
        v = emulate(c)
        ok = torch.equal(v.view(torch.int16), W[name].cpu().view(torch.int16))
        print(name, "shift", sh, "base", c["base"], f"escapes {100*c['rows'].numel()/W[name].numel():.3f}%", "lossless", ok)
