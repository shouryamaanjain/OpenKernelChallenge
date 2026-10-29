# agent_m256: copy (Oct 29) of scratch/agent_router4/common4.py: shared helpers (build, weights, exactness checks, judge-style timing). Runs inside the okc container.
import os, sys, time, statistics, hashlib
import torch
ROOT = '/work/muse_bf16_proj'
HERE = ROOT + "/scratch/agent_m256"
sys.path.insert(0, ROOT)
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import reference as ref
from torch.utils.cpp_extension import load_inline

BF = torch.bfloat16
HDR = '#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n'


def build(name, cuda_src, cpp_decls, funcs, flags=()):
    h = hashlib.sha256((cuda_src + cpp_decls + ' '.join(flags)).encode()).hexdigest()[:10]
    t0 = time.time()
    ext = load_inline(f'{name}_{h}', cpp_sources=cpp_decls, cuda_sources=HDR + cuda_src, functions=funcs,
                      extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-lineinfo'] + list(flags),
                      extra_ldflags=['-lcuda'], verbose=bool(os.environ.get('VERBOSE')))
    print(f'[build] {name} {time.time() - t0:.0f}s', flush=True)
    return ext


_W = None


def weights():
    """(all weights, router fp32 [256, 8192], hi, lo) on cuda."""
    global _W
    if _W is None:
        W = ref.generate_weights(ref.WEIGHTS_SEED)
        w = W['router'].contiguous()
        hi = w.to(BF)
        lo = (w - hi.float()).to(BF)
        _W = (W, w, hi, lo)
    return _W


def onehot_inputs(m, seed=9):
    g = torch.Generator(device='cuda').manual_seed(seed)
    cols = torch.randint(8192, (m,), generator=g, device='cuda')
    p = torch.randint(3, 8, (m,), generator=g, device='cuda')
    sg = torch.randint(2, (m,), generator=g, device='cuda') * 2 - 1
    vals = (sg * 2.0 ** p).float()
    xo = torch.zeros((m, 8192), device='cuda')
    xo[torch.arange(m, device='cuda'), cols] = vals
    return xo.to(BF), cols, vals


def check(fn, m, seeds=(7, 11), tol=2e-5, reps=2):
    """fn(x, out). FP64 rel L2 < tol on generate_input data (normal and outliers) + reference.check_implementation
    (probe rows) + bitwise-exact one-hot rows (= fp32 2^p (hi + lo)); each case run `reps` times (epoch protocol)."""
    W, w, hi, lo = weights()
    worst = 0.0
    for sd in seeds:
        for dist in ('normal', 'outliers'):
            data = ref.generate_input(m, 'router', seed=sd, dist=dist)
            x = data['x']
            for _ in range(reps):
                out = torch.full((m, 256), float('nan'), device='cuda')
                fn(x, out)
                torch.cuda.synchronize()
                refo = x.double() @ w.double().t()
                err = float((out.double() - refo).norm() / refo.norm())
                worst = max(worst, err)
                ok, msg = ref.check_implementation(data, out, W)
                if not ok or not err < tol:
                    return False, f'seed {sd} {dist}: err {err:.2e} {msg}'
    xo, cols, vals = onehot_inputs(m)
    out = torch.full((m, 256), float('nan'), device='cuda')
    fn(xo, out)
    torch.cuda.synchronize()
    exp = vals[:, None] * (hi.float() + lo.float())[:, cols].t()
    if not bool(torch.equal(out, exp)):
        bad = (out != exp).nonzero()
        return False, f'one-hot rows not exact ({bad.shape[0]} mismatches, first {bad[:3].tolist()})'
    return True, f'err {worst:.1e}, one-hot exact'


def graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


FL = None


def flush():
    global FL
    if FL is None:
        FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
    FL.sum()


def _tg(gs, reps, cold=True):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            if cold:
                flush()
            else:
                torch.cuda._sleep(200000)   # keeps the GPU busy while the host enqueues the replay (no host gap)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record()
            ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]


def time_fns(named, reps=41, rounds=5, cold=True):
    """named: [(name, fn)] with fn() launching one kernel. Judge-style: cold L2 (256 MB read before each replay), CUDA
    graph of the single launch, median over reps, median over rounds, minus a trivial-kernel graph (us)."""
    flush()
    z = torch.zeros(1, device='cuda')
    gs = [graph(fn) for _, fn in named] + [graph(lambda: z.add_(1))]
    _tg(gs, 5, cold)
    res = [_tg(gs, reps, cold) for _ in range(rounds)]
    tf = statistics.median(r[-1] for r in res)
    out = []
    for i, (nm, _) in enumerate(named):
        v = [r[i] - r[-1] for r in res]
        out.append((nm, statistics.median(v), min(v), max(v)))
    return out, tf


def report(title, rows, tf):
    print(f'== {title} (trivial graph {tf:.2f} us; t = median - trivial, [min..max over rounds])', flush=True)
    for nm, t, lo_, hi_ in rows:
        print(f'   {t:6.2f}  [{lo_:5.2f} .. {hi_:5.2f}]  {nm}', flush=True)


def timeline(fn, tl, G, nst=4, reps=9, cold=True):
    """Replays fn's graph `reps` times (cold L2), returns [G, nst] stamps in us relative to the earliest stamp 0
    (median over replays)."""
    g = graph(fn)
    vals = []
    for _ in range(reps):
        if cold:
            flush()
        else:
            torch.cuda._sleep(200000)
        g.replay()
        torch.cuda.synchronize()
        a = tl[:G * nst].view(G, nst).double()
        t0 = a[:, 0].min()
        vals.append((a - t0) / 1e3)
    return torch.stack(vals).median(dim=0).values
