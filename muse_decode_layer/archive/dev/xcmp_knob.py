"""Bitwise A/B of a layer knob: python xcmp_knob.py layer.py NAME v0 v1 [NAME2 v0 v1 ...]
Runs kernel_fn (eager, then graph replay) on T = 1..8 inputs (batch x q_len, several local_start values so that 0..8
local experts are hit) with every knob at v0, then at v1, and compares all outputs bitwise."""
import sys, importlib.util, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import reference as ref

L_ = sys.argv[1]
kn = sys.argv[2:]
knobs = [(kn[i], int(kn[i + 1]), int(kn[i + 2])) for i in range(0, len(kn), 3)]
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
spec = importlib.util.spec_from_file_location("xc", L_)
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
st = L.prepare(w)
cases = []
for (b, q) in ((1, 1), (2, 1), (3, 1), (5, 1), (8, 1), (1, 8), (7, 1)):
    for ls in (0, 32, 96, 224):
        cases.append(dict(batch=b, ctx=3000, layer="sliding" if (b + ls) % 2 else "full", seed=11 + b + q + ls, q_len=q,
                          local_start=ls))


def run(val_idx):
    for nm, a, b_ in knobs:
        setattr(L, nm, (a, b_)[val_idx])
    outs = []
    for c in cases:
        data = ref.generate_input(**c)
        o = L.kernel_fn(data, st)
        torch.cuda.synchronize()
        outs.append([t.clone() if torch.is_tensor(t) else t for t in o])
        g = torch.cuda.CUDAGraph()
        s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_):
            L.kernel_fn(data, st)
        torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
        with torch.cuda.graph(g):
            og = L.kernel_fn(data, st)
        g.replay(); torch.cuda.synchronize()
        outs.append([t.clone() if torch.is_tensor(t) else t for t in og])
    return outs


A, B, C = run(0), run(1), run(1)


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / a.norm().clamp_min(1e-30)).item()


for tag, X, Y in (("v0 vs v1", A, B), ("v1 vs v1 (run-to-run)", B, C)):
    worst = {}
    for i, (oa, ob) in enumerate(zip(X, Y)):
        for j, (ta, tb) in enumerate(zip(oa, ob)):
            if torch.is_tensor(ta) and ta.is_floating_point():
                r = rel(ta, tb)
                if r > worst.get(j, (0, None))[0]:
                    worst[j] = (r, cases[i // 2]["batch"] * cases[i // 2]["q_len"])
    print(f"xcmp {knobs} {tag}: worst relative L2 diff per output (value, T): {worst}", flush=True)
