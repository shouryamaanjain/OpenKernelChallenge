# mk ablations with cold vs warm L2 (warm emulates a faster-memory regime, closer to H200's balance)
import os, sys, statistics, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/scratch/v36patch.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
ext = sub._get_ext()
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=31, flush=True):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            if flush: FL.sum()
            else: gs[i].replay()        # warm: replay once right before (same data, now in L2)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
layer, MT, SPC, CL = "qkv_gate", 32, 4, 3
comp = sub.compress_bf16(W[layer]); S, KB = comp["S"], comp["KB"]
esc = sub.plan_mk(S, KB, SPC, CL, comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()).cuda()
x = torch.randn((32, 8192), device='cuda').to(torch.bfloat16); o = torch.empty((32, 2304), dtype=torch.bfloat16, device='cuda')
abs_ = (0, 1, 2, 4, 8, 7, 15)
gs = []
for ab in abs_:
    abl = 0 if ab == 0 else (256 | (ab << 9))
    gs.append(graph(lambda abl=abl: ext.mk_run(comp["units"], x, o, esc, KB, S, comp["base"], MT, SPC, CL, 3, comp["base"], 0, abl, nodbg)))
for flush in (True, False):
    ts = tg(gs + [gfix], flush=flush)
    print(("cold" if flush else "warm") + " L2: " + " | ".join(f"ab{ab} {t - ts[-1]:.2f}" for ab, t in zip(abs_, ts[:-1])), flush=True)
