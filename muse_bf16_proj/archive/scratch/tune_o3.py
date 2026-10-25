import os, sys, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v25.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
keep = sys.argv[1].split(',')
mode = sys.argv[2]
C = {k: v for k, v in sub.CANDS.items() if f"{k[0]}:{k[1]}" in keep}
if mode == "nodg_before":
    C = {k: ([c for c in v if c[0] != "dg"] if k != ("o", 32) else v) for k, v in C.items()}
elif mode == "nomk_o":
    C = {k: ([c for c in v if c[0] != "mk"] if k == ("o", 32) else v) for k, v in C.items()}
elif mode == "keepout":
    pass
sub.CANDS = C
print(C, flush=True)
KEEP = []
if mode == "keepout":
    og = sub._graph
    def g2(fn):
        KEEP.append(fn); return og(fn)
    sub._graph = g2
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def _time(graphs, reps=15):
    for r in range(reps):
        for i in range(len(graphs)):
            FL.sum(); torch.cuda.synchronize()
            try:
                graphs[i].replay(); torch.cuda.synchronize()
            except Exception as e:
                print("FAULT at graph", i, "rep", r, str(e)[:60], flush=True); raise
    return [1.0 * i for i in range(len(graphs))]
sub._time = _time
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = sub.prepare(W)
print("prepare ok", flush=True)
