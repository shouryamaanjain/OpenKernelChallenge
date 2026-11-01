"""v337 debug: router-only wgemmc logits and the rd / wq fp32 pooler vs fp64 references (prepare on judge weights)."""
import os, sys, torch
os.environ["MUSE_PRUK"] = "3"
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer")
from run import load_module  # noqa
ref = load_module("/work/muse_decode_layer/reference.py", "reference")
L = load_module(sys.argv[1], "lay")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
st = L.prepare(w)
ext = L._load()
for T in (16, 24, 32):
    h = (torch.randn(T, 8192, device="cuda") * 0.5).to(torch.bfloat16)
    p = torch.zeros(T, 4096, device="cuda"); lg = torch.zeros(T, 256, device="cuda")
    ext.wgemmc(*st["rt_c"], h, p, lg, 512, 0, 256, torch.zeros(0, device="cuda"), L._PREW | (L._pc_field(T) << 8), st["nozi"])
    torch.cuda.synchronize()
    r64 = h.double() @ (st["router_hi"].double() + st["router_lo"].double()).T
    print(f"T={T} router logits rel err {float((lg.double() - r64).norm() / r64.norm()):.3e}  p untouched {float(p.abs().max()):.1e}")
    if T <= 16:
        L._uk_mod().rd_run(st["pk_rd_units"], h, p, st["pk_rd_esc"], st["pk_KB"], st["pk_base"], 2, 2, 8, 1, 1, 49)
    else:
        L._uk_mod().wq_run(st["pk_wq_units"], h, p, st["pk_wq_esc"], st["pk_KB"], st["pk_base"], 32, 1, 1, 16, 8, st["pk_dbg"], (1 << 16) | (4 << 20) | (1 << 24))
    torch.cuda.synchronize()
    p64 = h.double() @ w["pooler"].double().T
    print(f"T={T} pooler rel err {float((p.double() - p64).norm() / p64.norm()):.3e}")
