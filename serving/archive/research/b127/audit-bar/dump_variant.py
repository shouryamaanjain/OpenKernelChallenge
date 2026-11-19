"""audit-bar: dump the PTX prologue of an instrumented variant's _apply_lookup (to compare with the real kernel).
  python3 dump_variant.py VARIANT_PY OUT_PTX"""
import importlib.util, sys
import torch
spec = importlib.util.spec_from_file_location("v", sys.argv[1]); M = importlib.util.module_from_spec(spec)
sys.modules["v"] = M; spec.loader.exec_module(M)
W, SLOTS, K, bs = M.W, 7, 16, 32
pool = (torch.arange(W, device="cuda", dtype=torch.int32) % 4).repeat(bs + 1, 1)
rows = torch.arange(1, bs + 1, device="cuda"); anchors = rows.new_full((bs,), W - 1)
best = pool.new_full((bs + 1,), -1); out = rows.new_zeros((bs, SLOTS))
M.PROBE = torch.zeros((bs, 128), dtype=torch.int32, device="cuda")
M.substitute_lookup(pool, rows, anchors, best, out, torch.ones(bs, dtype=torch.uint8, device="cuda"), torch.randn(bs, SLOTS, K, K, device="cuda"))
torch.cuda.synchronize()
for dev, entry in M._apply_lookup.device_caches.items():
    for key, ck in entry[0].items():
        open(sys.argv[2], "w").write(ck.asm["ptx"])
