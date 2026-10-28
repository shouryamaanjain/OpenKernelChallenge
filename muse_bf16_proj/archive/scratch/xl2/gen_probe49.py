# probe49 (check run): x-traffic / W-ring cost on the judge GPU. kernel_fn is plain torch (passes the tests).
import sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
sys.path.insert(0, root + 'scratch/xl2')
from cfgs49 import CFGS, xr_list
cu = xr_list() + open(root + 'scratch/xl2/xr_kernels.cu').read()
src = open(root + 'probe/probe47.py').read()
i = src.index('SP_CUDA = r"""'); j = src.index('"""', i + 14) + 3
src = src[:i] + 'SP_CUDA = r"""' + cu + '"""' + src[j:]
i = src.index('def _probe(dev):'); j = src.index('def prepare(weights')
body = '''def _probe(dev):
    t0 = time.time()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    ext = load_inline("xr_probe49", cpp_sources="void xr_run(torch::Tensor w, torch::Tensor xg, torch::Tensor out, int64_t S, int64_t XS, int64_t R, int64_t NC, int64_t MC, int64_t RD, int64_t WR, int64_t ctas, int64_t nch, int64_t xtot, int64_t rot);",
                      cuda_sources=SP_CUDA, functions=["xr_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    print("XR GPU", torch.cuda.get_device_name(dev), f"compiled {time.time() - t0:.0f}s", flush=True)
    FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    def tg(gs, reps=41):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    z = torch.zeros(1, device=dev); gfix = _graph(lambda: z.add_(1))
    W = torch.randint(0, 255, (64 << 20,), dtype=torch.uint8, device=dev)
    X = torch.randint(0, 255, (1 << 20,), dtype=torch.uint8, device=dev)
    out = torch.zeros(1 << 16, dtype=torch.int32, device=dev)
    gs = [_graph(lambda c=c: ext.xr_run(W, X, out, c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11])) for c in CFGS]
    for rnd in range(3):
        ts = tg(gs + [gfix])
        for c, t in zip(CFGS, ts[:-1]):
            nb = c[8] * c[9] * c[1]
            _p(f"XR{rnd} {c[0]:16s} t={t - ts[-1]:6.2f} W={nb / 1e6:5.1f}MB")
        _p(f"XR{rnd} gfix {ts[-1]:.2f}")
    print(f"XR done {time.time() - t0:.0f}s", flush=True)


'''
src = src[:i] + body + src[j:]
src = src.replace('[P47-END]', '[P49-END]').replace('probe47:', 'probe49:').replace('CFGS = @@CFGS@@', '').replace('RCFGS = @@RCFGS@@', '')
open(root + 'probe/probe49.py', 'w').write(src)
print('wrote probe/probe49.py', len(src))
