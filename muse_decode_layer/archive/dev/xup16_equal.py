"""Bitwise check: v482 kernel_fn outputs with _XUP 0 vs 1 (and repeat stability) on judge-like inputs at T = 1 and T = 8.
python3 dev/xup_equal.py sub_v482.py [iters]"""
import sys, json, importlib.util, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
iters = int(sys.argv[2]) if len(sys.argv) > 2 else 200
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
bad = 0
for c in cases:
    if not (8 < c["batch"] * c.get("q_len", 1) <= 16):
        continue
    cc = {k: v for k, v in c.items() if k not in ("load", "weight", "repeats")}
    cc.update(ref.case_fields(cc, w))
    data = ref.generate_input(**cc, device="cuda")
    exp = ref.ref_kernel(data, w)
    def rel(o):
        return float((o[1].double() - exp[1].double()).norm() / exp[1].double().norm())
    res = {}
    for xu in (0, 1):
        L._XUP16 = xu
        outs = [[t.clone() for t in L.kernel_fn(data, st)] for _ in range(iters)]
        base = outs[0]
        ndiff = sum(0 if all(torch.equal(a, b) for a, b in zip(base, o)) else 1 for o in outs[1:])
        mx = max(float((a.float() - b.float()).abs().max()) for o in outs[1:] for a, b in zip(base[:2], o[:2])) if iters > 1 else 0.0
        errs = [rel(o) for o in outs]
        ids_same = all(torch.equal(o[2].sort(-1).values, base[2].sort(-1).values) for o in outs)
        res[xu] = (ndiff, mx, min(errs), max(errs), ids_same, base)
        print(f"{c['load']:9s} {c['layer']:7s} XUP {xu}: {ndiff}/{iters - 1} calls differ from call 0 (max abs {mx:.2e}); stream rel err vs ref {min(errs):.3e}..{max(errs):.3e}; routes stable {ids_same}", flush=True)
    L._XUP16 = 0
    x01 = max(float((a.float() - b.float()).abs().max()) for a, b in zip(res[0][5][:2], res[1][5][:2]))
    print(f"   XUP0 vs XUP1 call 0: max abs {x01:.2e}", flush=True)
    if res[1][3] > 1.5 * res[0][3] + 1e-6:
        bad += 1
print("XUP EQUAL DONE bad", bad)
