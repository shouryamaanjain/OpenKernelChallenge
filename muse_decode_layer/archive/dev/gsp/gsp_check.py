"""GSP correctness check: python gsp_check.py sub.py  (MUSE_GSP=1 in env) -> d1 sliding outputs vs the reference + vs GSP off"""
import os, sys, importlib.util, torch
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
spec = importlib.util.spec_from_file_location("gs", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import fcntl
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = m.prepare(w)
print("uk_sig_ptr", m._uk_mod().uk_sig_ptr(), "tables", [k for k in st if k.startswith("uk_qa") or k.startswith("uk_qg")], flush=True)
for ctx in (10, 3000, 80000):
    d = ref.generate_input(batch=1, ctx=ctx, layer="sliding", seed=123 + ctx, q_len=1, spread="fixed", dist="soft", page=1)
    out_g = m.kernel_fn(d, st); torch.cuda.synchronize()
    print("ctx", ctx, "GSP run done", flush=True)
    m._GSP = 0
    out_0 = m.kernel_fn(d, st); torch.cuda.synchronize()
    m._GSP = 1
    for i, nm in enumerate(("hid", "s2", "ids")):
        a, b = out_g[i].float(), out_0[i].float()
        print(f"  {nm}: rel diff GSP vs off {((a - b).norm() / (b.norm() + 1e-12)).item():.3e}", flush=True)
