import sys, time, statistics, torch, inspect
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
import deep_gemm
print(inspect.signature(deep_gemm.bf16_gemm_nt))
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tgraphs(gs, reps=30):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
empty = graph(lambda: None)
ms = [int(v) for v in sys.argv[1].split(',')] if len(sys.argv) > 1 else [16, 32, 128, 256]
for layer in ["qkv_gate", "o", "pooler", "unpooler"]:
    w = W[layer].contiguous()
    for m in ms:
        x = torch.randn((m, w.shape[1]), device='cuda').to(torch.bfloat16)
        o1 = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device='cuda')
        o2 = torch.empty_like(o1)
        refo = x.double() @ w.double().t()
        t0 = time.time()
        try:
            deep_gemm.bf16_gemm_nt(x, w, o2)
            torch.cuda.synchronize()
            err = float((o2.double() - refo).norm() / refo.norm())
        except Exception as e:
            print(layer, m, "deep_gemm failed", str(e)[:200]); continue
        jt = time.time() - t0
        gs = [empty, graph(lambda: torch.mm(x, w.t(), out=o1)), graph(lambda: deep_gemm.bf16_gemm_nt(x, w, o2))]
        ts = tgraphs(gs)
        print(f"{layer:9s} m={m:4d} cublas {ts[1]-ts[0]:6.2f}  deep_gemm {ts[2]-ts[0]:6.2f}  (err {err:.1e}, first call {jt:.1f}s)", flush=True)
