import os, sys, importlib.util, torch
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
spec = importlib.util.spec_from_file_location("mp", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
st = m.prepare(w)
for (b, ql, layer) in ((8, 1, "sliding"), (16, 1, "sliding"), (1, 8, "full"), (32, 1, "full"), (16, 8, "sliding"), (32, 8, "sliding")):
    d = ref.generate_input(batch=b, ctx=3000, layer=layer, seed=77 + b, q_len=ql, spread="agentic", dist="soft", page=1)
    m._MPFR = 0
    o0 = [t.clone() for t in m.kernel_fn(d, st)]; torch.cuda.synchronize()
    m._MPFR = 1
    o1 = [t.clone() for t in m.kernel_fn(d, st)]; torch.cuda.synchronize()
    same_ids = bool(torch.equal(o0[2], o1[2]))
    dh = ((o0[0].float() - o1[0].float()).norm() / o0[0].float().norm()).item()
    print(f"B {b} L {ql} {layer}: ids identical {same_ids}  hid rel diff {dh:.2e}", flush=True)
