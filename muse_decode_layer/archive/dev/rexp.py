import sys, torch
sys.path.insert(0, "/work/muse_decode_layer")
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
router = w["router"].float() if "router" in w else None
print("keys with router:", [k for k in w if "rout" in k])
r = w[[k for k in w if "rout" in k and w[k].dim() == 2][0]].float()
hi = r.to(torch.bfloat16)
lo = (r - hi.float()).to(torch.bfloat16)
def ex(t):
    u = t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e = (u >> 7) & 0xFF
    e = e[e > 0]
    return int(e.float().median()), int(e.min()), int(e.max())
print("pooler exp median/min/max", ex(w["pooler"]))
print("router hi", ex(hi), "router lo", ex(lo))
