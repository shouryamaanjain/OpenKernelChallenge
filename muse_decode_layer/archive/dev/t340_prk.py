"""v340 debug: the fused 4608-row rd / wq pooler + router (fp32) vs fp64 references."""
import os, sys, torch
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer")
from run import load_module  # noqa
ref = load_module("/work/muse_decode_layer/reference.py", "reference")
L = load_module(sys.argv[1], "lay")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=int(sys.argv[2]) if len(sys.argv) > 2 else None)
st = L.prepare(w)
router64 = w["router"].double()
for T in ((9, 16) if "prk_wq_units" not in st else (9, 16, 24, 32)):
    h = (torch.randn(T, 8192, device="cuda") * 0.5).to(torch.bfloat16)
    po = st["prk_out"][:T]
    po.zero_()
    if T <= 16:
        L._uk_mod().rd_run(st["prk_rd_units"], h, po, st["prk_rd_esc"], st["prk_KB"], st["prk_rd_base"], 2, 2, 8, 1, 1, 49)
    else:
        L._uk_mod().wq_run(st["prk_wq_units"], h, po, st["prk_wq_esc"], st["prk_KB"], st["prk_wq_base"], 32, 1, 1, 16, 8, st["prk_dbg"],
                           (1 << 16) | (4 << 20) | (1 << 24))
    torch.cuda.synchronize()
    p64 = h.double() @ w["pooler"].double().T
    lg = po[:, 4096:4352].double() + po[:, 4352:].double() / (256.0 if "prk_wq_units" in st else 1.0)
    hl = (st["router_hi"].double() + st["router_lo"].double())
    l64 = h.double() @ hl.T
    lt = h.double() @ router64.T
    print(f"T={T} pooler rel {float((po[:, :4096].double() - p64).norm() / p64.norm()):.2e}  logits vs hi+lo {float((lg - l64).norm() / l64.norm()):.2e}"
          f"  vs fp32 router {float((lg - lt).norm() / lt.norm()):.2e}  max abs {float((lg - l64).abs().max()):.2e}")
