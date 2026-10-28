import importlib.util, sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', '/work/muse_bf16_proj/sub_v99.py'); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
w = W['qkv_gate']
comp = M.compress_bf16(w)
rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
p = M.plan_swq(rows, cols, hb, lb, comp["base"], 2304, 128, 1, 3)
print("plan", tuple(p.shape), "base", comp["base"])
for blk in (20, 26 * 3 + 1, 3 * 3 + 0):
    t = p[blk]
    valid = (t[:, 0] != -1)
    n = int(valid.sum())
    w0 = t[valid, 0].long() & 0xFFFFFFFF; w1 = t[valid, 1].long() & 0xFFFFFFFF
    rowsin = (w0 & 0xFF).tolist(); kin = (w0 >> 8).tolist()
    print(f"blk {blk}: n={n} rows {rowsin} k-range max {max(kin)} first-invalid at {int((~valid).nonzero()[0]) if (~valid).any() else -1}")
    wv = (w1 & 0xFFFF); vv = (w1 >> 16)
    print("   w hex", [hex(x) for x in wv.tolist()[:6]], "v hex", [hex(x) for x in vv.tolist()[:6]])
