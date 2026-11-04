# Off-bucket fallback: x @ W.T vs F.linear vs SGLang's _bf16_gemm_dispatch_impl (judge-style cold spans)
import fcntl, statistics, torch, torch.nn.functional as F, sys
sys.path.insert(0, '/work/muse_bf16_proj')
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl as disp
import reference as ref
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
def span(gs, reps=101):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in range(len(gs)):
            fl.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(x.elapsed_time(y) * 1e3 for x, y in e) for e in ev]
with open('/work/.gpu.lock', 'w') as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    gz = graph(lambda: z.add_(1))
    for layer, ms in (("qkv_gate", (160, 200, 240)), ("o", (200, 240)), ("unpooler", (160, 200, 240)), ("pooler", (160, 240))):
        w = W[layer].contiguous()
        for m in ms:
            x = torch.randn(m, w.shape[1], device='cuda').to(torch.bfloat16)
            gs = [gz, graph(lambda: x @ w.T), graph(lambda: F.linear(x, w)), graph(lambda: disp(x, w, None))]
            t = span(gs)
            print(f"{layer:8s} m={m}: x@W.T {t[1]-t[0]:6.2f} | F.linear {t[2]-t[0]:6.2f} | sglang dispatch {t[3]-t[0]:6.2f} us", flush=True)
