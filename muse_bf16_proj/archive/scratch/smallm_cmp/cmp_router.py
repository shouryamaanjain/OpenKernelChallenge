# Router m=8/16 (and 32): the public routertail_small_kernel<MT,16,8> (MIT, measurement only; theirs_port.py) vs our
# rd::rrt (current candidates and the new OPT bits). Correctness: reference.check_implementation (FP64, tol 1e-4,
# probe rows) + one-hot rows bit-exact vs fp32(2^p (hi + lo)). Timing as cmp.py (cold L2, graphs, interleaved,
# rounds x reps, medians; /work/.gpu.lock held while timing).
# usage (container): python3 cmp_router.py [m,...] [--rounds R] [--reps N] [--no-time]
import os, sys, time, statistics, fcntl, importlib.util, argparse
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = '/work/muse_bf16_proj'
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import reference as ref
from torch.utils.cpp_extension import load_inline
import hashlib
from theirs_port import p40_rt_pack, p40_rt_source, P40_RT_DECL, p40_rt_launch
from rdl import p40r_source, p40t_source, P40T_DECL, p40t_launch, p40t_units

ap = argparse.ArgumentParser()
ap.add_argument('ms', nargs='?', default='8,16')
ap.add_argument('--reps', type=int, default=61)
ap.add_argument('--rounds', type=int, default=9)
ap.add_argument('--no-time', action='store_true')
args = ap.parse_args() if __name__ == '__main__' else ap.parse_args([])
MS = [int(v) for v in args.ms.split(',')]
# ours: (name, (MT by m), S, WK, P, OPT); MT is taken from m (1 / 2 / 4)
OURS = {
    8: [('rrt_16_8_8', 16, 8, 8, 0), ('rrt_16_8_1', 16, 8, 1, 0), ('rrt_16_8_4', 16, 8, 4, 0),
        ('rrt_4_o1', 16, 8, 4, 1), ('rrt_4_o2', 16, 8, 4, 2), ('rrt_4_o4', 16, 8, 4, 4), ('rrt_4_o8', 16, 8, 4, 8),
        ('rrt_4_o3', 16, 8, 4, 3), ('rrt_4_o11', 16, 8, 4, 11), ('rrt_4_o15', 16, 8, 4, 15), ('rrt_8_o1', 16, 8, 8, 1),
        ('rrt_1_o1', 16, 8, 1, 1), ('rrt_4_o9', 16, 8, 4, 9)],
    16: [('rrt_16_8_4', 16, 8, 4, 0), ('rrt_16_8_1', 16, 8, 1, 0), ('rrt_16_8_8', 16, 8, 8, 0),
         ('rrt_4_o1', 16, 8, 4, 1), ('rrt_4_o2', 16, 8, 4, 2), ('rrt_4_o4', 16, 8, 4, 4), ('rrt_4_o8', 16, 8, 4, 8),
         ('rrt_4_o3', 16, 8, 4, 3), ('rrt_4_o11', 16, 8, 4, 11), ('rrt_4_o15', 16, 8, 4, 15), ('rrt_1_o1', 16, 8, 1, 1),
         ('rrt_4_o9', 16, 8, 4, 9)],
    32: [('rrt_16_4_4', 16, 4, 4, 0), ('rrt_4_4_o1', 16, 4, 4, 1), ('rrt_4_4_o3', 16, 4, 4, 3), ('rrt_4_4_o9', 16, 4, 4, 9)],
}


def mt_of(m):
    return 1 if m <= 8 else 2 if m <= 16 else 4


def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda') if __name__ == '__main__' else None


def tg(gs, reps):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]


def build(insts):
    src = p40r_source(open(ROOT + '/src/rd.cu').read(), []) + p40t_source(insts)
    src += '\n' + p40_rt_source(open(os.path.join(HERE, 'theirs', 'rt__CUDA.cu')).read())
    decl = '#include <pybind11/pybind11.h>\n#include <stdint.h>\n' + P40T_DECL + P40_RT_DECL + \
        'int64_t p40r_rd(int inst, int64_t w, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int KB, int base, int64_t stream, int query);\n'
    nm = 'smc_router_' + hashlib.sha256(src.encode()).hexdigest()[:10]
    return load_inline(nm, decl, cuda_sources=src, functions=['p40t_rrt', 'routertail_small', 'p40r_rd'],
                       extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


def main():
    t0 = time.time()
    insts = []
    for m in MS:
        for name, s, wk, p, o in OURS[m]:
            i = (mt_of(m), s, wk, p, o)
            if i not in insts:
                insts.append(i)
    ext = build(insts)
    spec = importlib.util.spec_from_file_location('sub55', ROOT + '/sub_v55.py')
    sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
    W = ref.generate_weights(ref.WEIGHTS_SEED)
    w = W['router'].contiguous()
    hi = w.to(torch.bfloat16); lo = (w - hi.float()).to(torch.bfloat16)
    bunits = torch.stack([sub.bf16_units(hi), sub.bf16_units(lo)], dim=2).reshape(16, 256, 2048).cuda()
    exact_w = (hi.float() + lo.float())
    their = p40_rt_pack(w)
    print(f"GPU {torch.cuda.get_device_name()} | build+pack {time.time() - t0:.0f}s", flush=True)
    z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
    ucache = {}
    for m in MS:
        data = ref.generate_input(m, 'router', seed=7)
        x = data['x']
        g = torch.Generator(device='cuda').manual_seed(9)
        xo = torch.zeros((m, 8192), device='cuda')
        xo[torch.arange(m, device='cuda'), torch.randperm(8192, generator=g, device='cuda')[:m]] = 8.0
        xo = xo.to(torch.bfloat16)
        refx = (xo.float() @ exact_w.t())        # one nonzero per row: exact in fp32
        keep, fns, names = [], [], []

        def add(name, fn, info=''):
            o = torch.empty((m, 256), dtype=torch.float32, device='cuda'); oo = torch.empty_like(o)
            try:
                rc = fn(x, o); torch.cuda.synchronize()
                if rc not in (None, 0):
                    raise RuntimeError(f'rc {rc}')
                ok, msg = ref.check_implementation(data, o, W)
                fn(xo, oo); torch.cuda.synchronize()
                exact = bool(torch.equal(oo, refx))
            except Exception as e:
                print(f"  router m={m} {name}: FAILED {str(e)[:160]}", flush=True); return
            print(f"  router m={m} {name}: check {ok} ({msg[:58]}) onehot-exact {exact} {info}", flush=True)
            if ok and exact:
                keep.extend([o, oo]); fns.append(lambda o=o, fn=fn: fn(x, o)); names.append(name)
        add('T_rt', lambda xx, oo: p40_rt_launch(ext, their, xx, oo), f"regs {p40_rt_launch(ext, their, x, torch.empty((m, 256), device='cuda'), query=2) // 1000}")
        add('T_rt_dup', lambda xx, oo: p40_rt_launch(ext, their, xx, oo))
        for name, s, wk, p, o in OURS[m]:
            key = (s, wk, bool(o & 4))
            if key not in ucache:
                ucache[key] = p40t_units(bunits, s, wk, rank_major=bool(o & 4))
            u = ucache[key]
            iid = insts.index((mt_of(m), s, wk, p, o))
            dummy = torch.empty((m, 256), dtype=torch.float32, device='cuda')
            r2 = p40t_launch(ext, iid, u, x, dummy, 2)
            add(name, lambda xx, oo, iid=iid, u=u: p40t_launch(ext, iid, u, xx, oo), f"regs {r2 // 1000} local {r2 % 1000}")
        if args.no_time:
            continue
        gs = [graph(f) for f in fns]
        allts = []
        with open('/work/.gpu.lock', 'w') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            tg(gs + [gfix], args.reps)       # warm-up round
            for rnd in range(args.rounds):
                ts = tg(gs + [gfix], args.reps)
                allts.append([t - ts[-1] for t in ts[:-1]])
        med = [statistics.median(c) for c in zip(*allts)]
        spread = [max(c) - min(c) for c in zip(*allts)]
        order = sorted(range(len(names)), key=lambda i: med[i])
        print(f"SUMMARY router m={m} ({args.rounds}x{args.reps}): " + " | ".join(f"{names[i]} {med[i]:.2f}" for i in order), flush=True)
        for i in order:
            print(f"  T router m={m} {names[i]:14s} {med[i]:6.2f}  (spread {spread[i]:.2f})", flush=True)
        del gs
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
