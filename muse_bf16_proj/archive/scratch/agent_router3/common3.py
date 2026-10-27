# agent_router3: shared helpers: build (rtc2 + rtw + rtws + rtx), packing, exactness checks, judge-style timing.
# Runs inside the okc container (project at /work/muse_bf16_proj).
import os, sys, time, statistics, fcntl, hashlib, contextlib
import torch
ROOT = '/work/muse_bf16_proj'
HERE = ROOT + '/scratch/agent_router3'
sys.path.insert(0, ROOT)
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import reference as ref
from torch.utils.cpp_extension import load_inline

BF = torch.bfloat16
CPP = """
void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);
void rtw_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);
void rtws_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);
void rtxp_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl, int64_t NT, int64_t EP, int64_t KBC, int64_t WSTG, int64_t PROMO, int64_t ABL);
void rtxh_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl, int64_t NTP, int64_t TP, int64_t KBC, int64_t XSTG, int64_t PROMO, int64_t ABL);
void rtx_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl, int64_t NT, int64_t ES, int64_t KBC, int64_t STG, int64_t PROMO, int64_t ABL);
"""
FUNCS = ['rtc2_run', 'rtw_run', 'rtws_run', 'rtx_run', 'rtxp_run', 'rtxh_run']


def cuda_source(rtx_list=None, rtx_file=None, rtxp_list=None, rtxh_list=None):
    defs = ''
    if rtxh_list:
        defs += '#define RTXH_LIST ' + ' '.join('RTXHL(' + ', '.join(str(v) for v in c) + ')' for c in rtxh_list) + '\n'
    if rtx_list:
        defs += '#define RTX_LIST ' + ' '.join('RTXL(' + ', '.join(str(v) for v in c) + ')' for c in rtx_list) + '\n'
    if rtxp_list:
        defs += '#define RTXP_LIST ' + ' '.join('RTXPL(' + ', '.join(str(v) for v in c) + ')' for c in rtxp_list) + '\n'
    srcs = [ROOT + '/src/rtc2.cu', ROOT + '/src/rtw.cu', ROOT + '/src/rtws.cu', rtx_file or (ROOT + '/src/rtx.cu'), HERE + '/rtx_passes.cu']
    body = ''
    for p in srcs:
        s = open(p).read()
        body += s + '\n#undef RTWL\n'
    return defs + body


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


def pack(hi, lo, es):
    """ES = 1: [8 expert tiles][128 kb][4 groups][hi 8 | lo 8][64] (row 16 g + q: hi, 16 g + 8 + q: lo of expert 8 g + q);
    ES = 0: [4][128 kb][hi 64 | lo 64][64] (= rtc2's router_pk64)."""
    if es:
        return torch.stack([hi.view(8, 4, 8, 128, 64).permute(0, 3, 1, 2, 4), lo.view(8, 4, 8, 128, 64).permute(0, 3, 1, 2, 4)],
                           dim=3).contiguous().view(-1, 64)
    return torch.stack([hi.view(4, 64, 128, 64).permute(0, 2, 1, 3), lo.view(4, 64, 128, 64).permute(0, 2, 1, 3)],
                       dim=2).contiguous().view(-1, 64)


def pack_nc(hi, lo, nc):   # rtwp / rtws packed [256 / NC][128][2][NC][64]
    return pack(hi, lo, 0) if nc == 64 else torch.stack(
        [hi.view(256 // nc, nc, 128, 64).permute(0, 2, 1, 3), lo.view(256 // nc, nc, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous().view(-1, 64)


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
