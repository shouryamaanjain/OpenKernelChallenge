# qkv with mk SPC=4 CL=3 (108 CTAs, uneven K split) vs current choices; correctness + timing
import os, sys, statistics, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v30.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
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
def tg(gs, reps=30):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
layer = sys.argv[1] if len(sys.argv) > 1 else "qkv_gate"
comp = sub.compress_bf16(W[layer]); S, KB = comp["S"], comp["KB"]
rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
keep = []
for m in (8, 16, 32):
    gs, names = [], []
    data = ref.generate_input(m, layer, seed=5 + m)
    x = data["x"]; n = W[layer].shape[0]
    for MT, SPC, CL, R in ((m if m > 8 else 8, 4, 3, 3), (m if m > 8 else 8, 4, 2, 3)):
        if MT == 8 and CL == 2: continue
        esc = sub.plan_mk(S, KB, SPC, CL, rows, cols, hb, lb).cuda()
        o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep += [o, esc]
        f = lambda o=o, esc=esc, MT=MT, SPC=SPC, CL=CL, R=R: ext.mk_run(comp["units"], x, o, esc, KB, S, comp["base"], MT, SPC, CL, R, comp["base"], 0, 0, nodbg)
        try:
            f(); torch.cuda.synchronize()
        except Exception as e:
            print("ERR", m, (MT, SPC, CL, R), str(e)[:150]); continue
        ok, msg = ref.check_implementation(data, o, W)
        print(f"m={m} mk{(MT, SPC, CL, R)}: {'OK' if ok else 'BAD'} {msg[:90]}", flush=True)
        gs.append(graph(f)); names.append(f"mk{(MT, SPC, CL, R)}")
    o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep.append(o)
    gs.append(graph(lambda o=o: torch.mm(x, W[layer].t(), out=o))); names.append("cublas")
    ts = tg(gs + [gfix])
    print(f"m={m}: " + " | ".join(f"{nm} {t - ts[-1]:.2f}" for nm, t in zip(names, ts[:-1])), flush=True)
