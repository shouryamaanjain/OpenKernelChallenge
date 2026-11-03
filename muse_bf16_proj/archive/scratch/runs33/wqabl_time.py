# Consumer breakdown of the m=32 wq picks on the H100 (judge-style: L2 flush + graph replay, median us minus a trivial
# graph): abl 0 full | 10 no W / x data (ring mechanics only) | 1 no wgmma | 4 no decode | 5 no wgmma + decode |
# 15 skeleton | 42 no W data, no x producer / waits.
#   python scratch/runs33/wqabl_time.py scratch/runs33/wqabl.py
import importlib.util, sys, statistics, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
PICKS = {('unpooler', 32): ('wq', 32, 1, 1, 12, 16, 1, 4, 1), ('qkv_gate', 32): ('wq', 32, 1, 3, 16, 12, 1, 4, 1)}
M.CANDS = {k: [v] for k, v in PICKS.items()}
M.LAYER_NAMES = sorted({k[0] for k in PICKS})
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
ext = M._get_ext()
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
z = torch.zeros(1, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
for (layer, m), ch in PICKS.items():
    N, K = W[layer].shape
    x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
    out = torch.empty(m, N, device='cuda', dtype=torch.bfloat16)
    so = ch[8]
    wsrc_ = st[f"{layer}_wqu{ch[2]}" + (f"_so{ch[3]}" if so else "")]
    dp = ((ch[6] % 20) << 16) | (ch[7] << 20) | (so << 24) | ((ch[6] // 20) << 25)
    def call(abl):
        ext.wq_run(wsrc_, x, out, st["plans"][(layer, ch)], st[layer + "_KB"], st[layer + "_base"], ch[1], ch[2], ch[3], ch[4], ch[5], st["nodbg"], dp | abl)
    ABL = (0, 10, 1, 4, 5, 15, 42)
    gs = [graph(lambda a=a: call(a)) for a in ABL] + [graph(lambda: z.add_(1))]
    ref_ = (x.double() @ W[layer].double().t())
    call(0); torch.cuda.synchronize()
    err = ((out.double() - ref_).norm() / ref_.norm()).item()
    ts = [[] for _ in gs]
    for r in range(61):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); torch.cuda.synchronize()
            ts[i].append(a.elapsed_time(b) * 1e3)
    med = [statistics.median(t) for t in ts]
    print(f"{layer} m={m} {ch} err {err:.1e}: " + " | ".join(f"abl {a}: {med[i] - med[-1]:6.2f}" for i, a in enumerate(ABL)), flush=True)
