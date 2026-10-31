# agent_router2: shared helpers (build the combined router extension, exactness checks, judge-style timing).
# Runs inside the okc container (project at /work/muse_bf16_proj).
import os, sys, time, statistics, fcntl, hashlib, contextlib
import torch
ROOT = '/work/muse_bf16_proj'
HERE = ROOT + '/scratch/agent_router2'
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import reference as ref
from torch.utils.cpp_extension import load_inline
from rq_host import *

BF = torch.bfloat16
CPP = """
void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);
void rrt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P);
void rrz_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P, int64_t base_hi, int64_t base_lo, int64_t WR);
void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);
void rq_f32_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NW, int64_t RPC);
void rq_z1_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NW, int64_t HZC, int64_t base_hi, int64_t base_lo);
void rq_zc_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P, int64_t OPT, int64_t WR, int64_t MINB, int64_t base_hi, int64_t base_lo);
void rq_zs_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t MH, int64_t CS, int64_t WK, int64_t P, int64_t OPT, int64_t MINB, int64_t base_hi, int64_t base_lo);
void rq_zs4_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t MH, int64_t CS, int64_t WK, int64_t P, int64_t OPT, int64_t MINB, int64_t base_hi, int64_t base_lo);
std::vector<int64_t> rq_info(int64_t kind, int64_t a, int64_t b, int64_t c, int64_t d, int64_t e, int64_t f, int64_t g);
"""
FUNCS = ['rt14_run', 'rrt_run', 'rrz_run', 'rtc2_run', 'rq_f32_run', 'rq_z1_run', 'rq_zc_run', 'rq_zs_run', 'rq_zs4_run', 'rq_info']


def cuda_source(f32_list, z1_list, zc_list, rrt_list, rrz_list, zs_list=(), root=ROOT, zs4_list=()):
    """One translation unit: the reference kernels (rt14, rrt copy, rrz, rtc2) + rq, with the given instantiation lists."""
    defs = ('#define RQ_F32_LIST ' + ' '.join(f'X({a}, {b})' for a, b in f32_list) + '\n'
            + '#define RQ_Z1_LIST ' + ' '.join(f'X({a}, {b})' for a, b in z1_list) + '\n'
            + '#define RQ_ZC_LIST ' + ' '.join('X(' + ', '.join(str(v) for v in c) + ')' for c in zc_list) + '\n'
            + '#define RQ_ZS_LIST ' + ' '.join('X(' + ', '.join(str(v) for v in c) + ')' for c in zs_list) + '\n'
            + '#define RQ_ZS4_LIST ' + ' '.join('X(' + ', '.join(str(v) for v in c) + ')' for c in zs4_list) + '\n'
            + '#define RRT_LIST ' + ' '.join('RRTX(' + ', '.join(str(v) for v in c) + ')' for c in rrt_list) + '\n'
            + '#define RRZ_LIST ' + ' '.join('RRZW(' + ', '.join(str(v) for v in c) + ')' for c in rrz_list) + '\n')
    srcs = [root + '/src/rt14.cu', root + '/scratch/agent_router/rtr_base.cu', root + '/src/rrz.cu', root + '/src/rtc2.cu',
            root + '/src/rq.cu']
    return defs + '\n'.join(open(p).read() for p in srcs)


def build(name, src, flags=()):
    h = hashlib.sha256((src + CPP + ' '.join(flags)).encode()).hexdigest()[:10]
    t0 = time.time()
    ext = load_inline(f'{name}_{h}', cpp_sources=CPP, cuda_sources=src, functions=FUNCS,
                      extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'] + list(flags),
                      extra_ldflags=['-lcuda'], verbose=False)
    print(f'[build] {name} {time.time() - t0:.0f}s', flush=True)
    return ext


@contextlib.contextmanager
def gpu_lock():
    if os.environ.get('NOLOCK'):
        yield
        return
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


_W = None


def weights(seed=None):
    """(all weights, router fp32 [256, 8192], hi, lo) on cuda."""
    global _W
    if seed is None and _W is not None:
        return _W
    W = ref.generate_weights(ref.WEIGHTS_SEED if seed is None else seed)
    w = W['router'].contiguous()
    hi = w.to(BF)
    lo = (w - hi.float()).to(BF)
    r = (W, w, hi, lo)
    if seed is None:
        _W = r
    return r


def onehot_inputs(m, seed=9):
    g = torch.Generator(device='cuda').manual_seed(seed)
    cols = torch.randint(8192, (m,), generator=g, device='cuda')
    p = torch.randint(3, 8, (m,), generator=g, device='cuda')
    sg = torch.randint(2, (m,), generator=g, device='cuda') * 2 - 1
    vals = (sg * 2.0 ** p).float()
    xo = torch.zeros((m, 8192), device='cuda')
    xo[torch.arange(m, device='cuda'), cols] = vals
    return xo.to(BF), cols, vals


def check(fn, m, fp32=False, Wt=None, seeds=(7, 11, 13), tol=2e-5):
    """fn(x, out). FP64 rel L2 < tol on generate_input data (normal and outliers) + reference.check_implementation
    (probe rows) + bitwise-exact one-hot rows (= fp32 2^p (hi + lo), or 2^p w for an FP32 kernel)."""
    W, w, hi, lo = weights() if Wt is None else Wt
    worst = 0.0
    for sd in seeds:
        for dist in ('normal', 'outliers'):
            data = ref.generate_input(m, 'router', seed=sd, dist=dist)
            x = data['x']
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
    exp = vals[:, None] * (w if fp32 else (hi.float() + lo.float()))[:, cols].t()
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


def _tg(gs, reps):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record()
            ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]


def time_fns(named, reps=41, rounds=5):
    """named: [(name, fn)] with fn() launching one kernel. Judge-style: cold L2 (256 MB read before each replay), CUDA
    graph of the single launch, median over reps, median over rounds, minus a trivial-kernel graph (us)."""
    global FL
    if FL is None:
        FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
    z = torch.zeros(1, device='cuda')
    gs = [graph(fn) for _, fn in named] + [graph(lambda: z.add_(1))]
    _tg(gs, 5)
    res = [_tg(gs, reps) for _ in range(rounds)]
    tf = statistics.median(r[-1] for r in res)
    out = []
    for i, (nm, _) in enumerate(named):
        v = [r[i] - tf for r in res]
        out.append((nm, statistics.median(v), min(v), max(v)))
    return out, tf


def report(m, rows, tf):
    rows = sorted(rows, key=lambda r: r[1])
    print(f'== m={m} (trivial graph {tf:.2f} us; t = median - trivial, [min..max over rounds])', flush=True)
    for nm, t, lo_, hi_ in rows:
        print(f'   {t:6.2f}  [{lo_:5.2f} .. {hi_:5.2f}]  {nm}', flush=True)
