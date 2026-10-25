import statistics, fcntl, sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
import deep_gemm
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tm(g, reps=40):
    ev = []
    for _ in range(reps):
        FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); ev.append((a, b))
    torch.cuda.synchronize(); return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ev)
W = ref.generate_weights(ref.WEIGHTS_SEED)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
x0 = torch.zeros(1, device='cuda'); fixed = tm(graph(lambda: x0.add_(1)), 100)
print('fixed', fixed)
try:
    import quack.gemm_interface as qg
except Exception as e:
    qg = None; print('quack import fail', e)
for m in [128, 256]:
    for layer in ['qkv_gate', 'o', 'pooler', 'unpooler']:
        w = W[layer]; n, k = w.shape
        x = torch.randn(m, k, device='cuda').to(torch.bfloat16)
        res = {}
        out = torch.empty(m, n, dtype=torch.bfloat16, device='cuda')
        res['cublas'] = tm(graph(lambda: torch.mm(x, w.t(), out=out))) - fixed
        try:
            d = torch.empty(m, n, dtype=torch.bfloat16, device='cuda')
            deep_gemm.bf16_gemm_nt(x, w, d)
            torch.cuda.synchronize()
            err = (d.float() - out.float()).norm() / out.float().norm()
            res['deepgemm'] = tm(graph(lambda: deep_gemm.bf16_gemm_nt(x, w, d))) - fixed
            res['dg_err'] = float(err)
        except Exception as e:
            res['deepgemm'] = str(e)[:80]
        if qg is not None:
            try:
                o2 = qg.gemm(x, w.t())
                torch.cuda.synchronize()
                res['quack'] = tm(graph(lambda: qg.gemm(x, w.t()))) - fixed
            except Exception as e:
                res['quack'] = str(e)[:120]
        print(m, layer, res)
