# agent_router: shared helpers for the router kernel study (weights, packing, checks, judge-style timing).
# Runs inside the okc container (project at /work/muse_bf16_proj).
import os, sys, time, statistics, fcntl, hashlib
import torch
ROOT = '/work/muse_bf16_proj'
HERE = ROOT + '/scratch/agent_router'
sys.path.insert(0, ROOT)
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import reference as ref
from torch.utils.cpp_extension import load_inline

BF = torch.bfloat16


def perm_lane_elem(rows, cols):
    """(row, col) -> (lane, element 0..31 of the lane's 16 A registers) for the perm layout (as sub72 perm_lane_elem)."""
    g = rows & 7
    p = (rows >> 3) & 1
    c4 = (cols & 63) >> 4
    b = cols & 15
    lane = g * 4 + c4
    s, bb = b >> 2, b & 3
    r = p + 2 * (bb >> 1)
    e = s * 8 + r * 2 + (bb & 1)
    return lane, e


def bf16_units(wb):
    """BF16 [N, K] -> [N / 16, K / 64, 2048] uint8: per unit, lane l's 16 A-fragment registers (64 B) in order."""
    N, K = wb.shape
    rr_ = torch.arange(N).repeat_interleave(K)
    cc_ = torch.arange(K).repeat(N)
    ln_, el_ = perm_lane_elem(rr_, cc_)
    u = torch.zeros(N // 16, K // 64, 32, 32, dtype=torch.int16)
    u[rr_ // 16, cc_ // 64, ln_, el_] = wb.contiguous().view(torch.int16).cpu().flatten()
    return u.view(torch.uint8).view(N // 16, K // 64, 2048)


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


def rrt_units(hi, lo, CS, WK, _cache={}):
    """rrt plane-major units: [16 CS WK][2 KU][2048] (as sub72 prepare)."""
    key = (CS, WK, hi.data_ptr())
    if key in _cache:
        return _cache[key]
    KU = 128 // CS // WK
    if ('b', hi.data_ptr()) not in _cache:
        _cache[('b', hi.data_ptr())] = torch.stack([bf16_units(hi), bf16_units(lo)], dim=2).reshape(16, 256, 2048).cuda()
    b = _cache[('b', hi.data_ptr())]
    u = b.view(16, CS, WK, 2 * KU, 32, 4, 16).permute(0, 1, 2, 3, 5, 4, 6).reshape(16 * CS * WK, 2 * KU, 2048).contiguous()
    _cache[key] = u
    return u


def rtc2_pack(hi, lo):
    return torch.stack([hi.view(4, 64, 128, 64).permute(0, 2, 1, 3), lo.view(4, 64, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous().view(-1, 64)


def build(name, src, cpp, funcs, flags=()):
    h = hashlib.sha256((src + cpp + ' '.join(flags)).encode()).hexdigest()[:10]
    t0 = time.time()
    ext = load_inline(f'{name}_{h}', cpp_sources=cpp, cuda_sources=src, functions=funcs,
                      extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'] + list(flags),
                      extra_ldflags=['-lcuda'], verbose=False)
    print(f'[build] {name} {time.time() - t0:.0f}s', flush=True)
    return ext


def make_inputs(m, seed=7):
    data = ref.generate_input(m, 'router', seed=seed)
    return data


def onehot_inputs(m, seed=9):
    g = torch.Generator(device='cuda').manual_seed(seed)
    cols = torch.randint(8192, (m,), generator=g, device='cuda')
    p = torch.randint(3, 8, (m,), generator=g, device='cuda')
    sg = torch.randint(2, (m,), generator=g, device='cuda') * 2 - 1
    vals = (sg * 2.0 ** p).float()
    xo = torch.zeros((m, 8192), device='cuda')
    xo[torch.arange(m, device='cuda'), cols] = vals
    return xo.to(BF), cols, vals


def check(fn, m, seeds=(7, 11)):
    """fn(x, out) -> runs the kernel. Returns (ok, message): FP64 rel L2 < 2e-5 on generate_input data (incl. its probe
    rows via reference.check_implementation) and bitwise-exact one-hot rows (= fp32 2^p (hi + lo))."""
    W, w, hi, lo = weights()
    worst = 0.0
    msgs = []
    for sd in seeds:
        data = make_inputs(m, sd)
        x = data['x']
        out = torch.full((m, 256), float('nan'), device='cuda')
        fn(x, out)
        torch.cuda.synchronize()
        refo = x.double() @ w.double().t()
        err = float((out.double() - refo).norm() / refo.norm())
        worst = max(worst, err)
        ok, msg = ref.check_implementation(data, out, W)
        if not ok or not err < 2e-5:
            return False, f'seed {sd}: err {err:.2e} {msg}'
    xo, cols, vals = onehot_inputs(m)
    out = torch.full((m, 256), float('nan'), device='cuda')
    fn(xo, out)
    torch.cuda.synchronize()
    exp = vals[:, None] * (hi.float() + lo.float())[:, cols].t()
    exact = bool(torch.equal(out, exp))
    if not exact:
        bad = (out != exp).nonzero()
        return False, f'one-hot rows not exact ({bad.shape[0]} mismatches, first {bad[:3].tolist()})'
    return True, f'err {worst:.1e}, one-hot exact'


FL = None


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


def time_fns(named, reps=61, rounds=7):
    """named: list of (name, fn) with fn() launching one kernel. Judge-style: cold L2 (256 MB read before each replay),
    CUDA graph of the single launch, median over reps, median over rounds, minus a trivial-kernel graph (us)."""
    global FL
    if FL is None:
        FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
    z = torch.zeros(1, device='cuda')
    gs = [graph(fn) for _, fn in named] + [graph(lambda: z.add_(1))]
    if os.environ.get('NOLOCK'):   # the whole script already runs under `timeout N flock /work/.gpu.lock ...`
        _tg(gs, 5)
        res = [_tg(gs, reps) for _ in range(rounds)]
    else:
        with open('/work/.gpu.lock', 'w') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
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
