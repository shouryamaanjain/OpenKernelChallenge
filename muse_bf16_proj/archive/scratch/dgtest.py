import sys, statistics, fcntl, torch, inspect
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
import deep_gemm
print(inspect.signature(deep_gemm.bf16_gemm_nt))
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def tm(gs, reps=20):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
for name in ['pooler', 'unpooler', 'qkv_gate', 'o']:
    w = W[name]; N, K = w.shape
    for m in (128, 256):
        x = ref.generate_input(m, name, seed=5)['x']
        out = torch.empty((m, N), dtype=torch.bfloat16, device='cuda')
        try:
            deep_gemm.bf16_gemm_nt(x, w, out); torch.cuda.synchronize()
            err = float((out.float() - (x @ w.t()).float()).abs().max())
            ts = tm([graph(lambda: deep_gemm.bf16_gemm_nt(x, w, out)), graph(lambda: torch.mm(x, w.t())), gfix])
            print(f"{name} m={m}: deepgemm {ts[0] - ts[2]:.2f} | cublas {ts[1] - ts[2]:.2f} | maxdiff {err:.3g}", flush=True)
        except Exception as e:
            print(name, m, 'ERR', str(e)[:200])
