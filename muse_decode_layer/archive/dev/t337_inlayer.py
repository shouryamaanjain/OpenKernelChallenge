"""v337 debug: kernel_fn routing / outputs with _PRUK 0 vs 2 on a T 17..32 test case."""
import os, sys, json, torch
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer")
from run import load_module, gen  # noqa
ref = load_module("/work/muse_decode_layer/reference.py", "reference")
L = load_module(sys.argv[1], "lay")
L._PRUK_PREP = 1
cases = json.load(open("/work/muse_decode_layer/cases.json"))["tests"]
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
st = L.prepare(w)
for ci in [int(i) for i in sys.argv[2].split(",")]:
    case = cases[ci]
    data = gen(ref, case, w, seed=case.get("seed", 1))
    outs = {}
    for pr in (0, 2, 3, 0):
        L._PRUK = pr
        o = L.kernel_fn(data, st)
        torch.cuda.synchronize()
        outs.setdefault(pr, []).append([t.clone() for t in o])
    a0, a1 = outs[0][0], outs[0][1]
    b = outs[2][0]
    print(case, "ids same 0 vs 0:", bool(torch.equal(a0[2], a1[2])), "| 0 vs 2:", bool(torch.equal(a0[2], b[2])),
          "| out rel 0 vs 2:", float((a0[0].float() - b[0].float()).norm() / a0[0].float().norm()))
