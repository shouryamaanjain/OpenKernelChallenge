import os, sys, torch
sys.path.insert(0, "/work/harness")
from run import Impl, load_module  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
m = load_module("/work/muse_decode_layer/sub_v100.py", "sub")
st = m.prepare(weights)
tiles, off, esc = st["pr_c"]
off = off.cpu()
print("tiles", tiles.shape, "escapes total", int(off[-1]), "pooler", int(off[4096]), "router", int(off[-1] - off[4096]))
rb = torch.tensor([int(off[(r + 1) * 128] - off[r * 128]) for r in range(36)])
print("per row block:", rb.tolist())
for name in ("qkv_c", "unp_c"):
    if name in st:
        o = st[name][1].cpu(); print(name, "escapes", int(o[-1]), "tiles", o.numel() - 1)
