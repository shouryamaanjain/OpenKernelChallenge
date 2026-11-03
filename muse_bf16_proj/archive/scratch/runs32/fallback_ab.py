# Off-bucket fallback A/B (H100, judge-style): x @ W.T vs F.linear vs SGLang's _bf16_gemm_dispatch_impl, per (layer, m)
import sys, statistics, torch, torch.nn.functional as F
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from sglang.srt.layers.quantization import unquant as U
W = ref.generate_weights(ref.WEIGHTS_SEED)
fl = torch.ones(64 << 20, dtype=torch.float32, device='cuda'); z = torch.zeros(1, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def times(gs, reps=61):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            fl.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
gz = graph(lambda: z.add_(1))
for layer, m in [("qkv_gate", 64), ("qkv_gate", 160), ("qkv_gate", 200), ("qkv_gate", 240), ("pooler", 160), ("unpooler", 200), ("o", 48)]:
    w = W[layer]; x = torch.randn(m, w.shape[1], device='cuda').to(torch.bfloat16)
    path = ("splitk" if (U._enable_bf16_splitk_gemm and U.use_bf16_splitk_gemm(m, w.shape[0], w.shape[1])) else
            "gemv" if (U._use_hopper_bf16_gemv is not None and U._use_hopper_bf16_gemv(m, w.shape[0], w.shape[1])) else
            "cutedsl" if (U._use_cutedsl_bf16_gemm is not None and U._use_cutedsl_bf16_gemm(m, w.shape[0], w.shape[1])) else "F.linear")
    gs = [graph(lambda: x @ w.T), graph(lambda: F.linear(x, w)), graph(lambda: U._bf16_gemm_dispatch_impl(x, w, None))]
    t0, *t = times([gz] + gs)
    print(f"{layer:9s} m={m:4d} sglang path {path:8s}: x@W.T {t[0]-t0:6.2f} | F.linear {t[1]-t0:6.2f} | dispatch {t[2]-t0:6.2f} us", flush=True)
