# Local side-by-side: the public entry's small-m kernels (theirs, MIT, measurement only; theirs_port.py) vs our current
# v52 routes (sub_v52._run) vs rd variants (src/rd.cu with the new options; rdl.py), on the shapes where the public
# entry wins on the H200: o m=1/8/16/32, unpooler (N=1024) m=1/8, qkv m=1/8/16.
# Correctness: reference.check_implementation on generate_input (FP64 reference, probe rows) + an exactness test
# (one-hot power-of-two rows: output must equal the bf16 weight column exactly). Timing: cold-L2 CUDA-graph replays
# (64 MB flush before each replay), configs interleaved (alternating order), ROUNDS rounds x REPS reps, median of the
# per-round medians; a tiny graph's time is subtracted. Timing runs hold /work/.gpu.lock.
# usage (in the okc container): python3 cmp.py [shape,...] [--only name,...] [--reps N] [--rounds R] [--no-ours]
#   shape = layer:m, e.g. o:8,qkv_gate:16 (default: all)
import os, sys, time, statistics, fcntl, importlib.util, argparse
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = '/work/muse_bf16_proj'
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import reference as ref
from theirs_port import *
from rdl import *
from variants import THEIRS, OURS_CUR, RD_VARIANTS

ap = argparse.ArgumentParser()
ap.add_argument('shapes', nargs='?', default='')
ap.add_argument('--only', default='')
ap.add_argument('--reps', type=int, default=31)
ap.add_argument('--rounds', type=int, default=3)
ap.add_argument('--no-ours', action='store_true')
ap.add_argument('--no-theirs', action='store_true')
ap.add_argument('--no-time', action='store_true')
args = ap.parse_args()
ALL = [('o', 1), ('o', 8), ('o', 16), ('o', 32), ('unpooler', 1), ('unpooler', 8), ('qkv_gate', 1), ('qkv_gate', 8), ('qkv_gate', 16)]
SHAPES = [(s.split(':')[0], int(s.split(':')[1])) for s in args.shapes.split(',')] if args.shapes else ALL
ONLY = set(args.only.split(',')) if args.only else None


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


FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')


def tg(gs, reps):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]


def onehot_x(m, K, seed):
    g = torch.Generator(device='cuda').manual_seed(seed)
    cols = torch.randperm(K, generator=g, device='cuda')[:m]
    p = torch.randint(3, 8, (m,), generator=g, device='cuda')
    s = torch.randint(0, 2, (m,), generator=g, device='cuda') * 2 - 1
    x = torch.zeros((m, K), device='cuda')
    x[torch.arange(m, device='cuda'), cols] = (s * 2.0 ** p).float()
    return x.to(torch.bfloat16)


def main():
    t0 = time.time()
    W = ref.generate_weights(ref.WEIGHTS_SEED)
    spec = importlib.util.spec_from_file_location('sub52', ROOT + '/sub_v52.py')
    sub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sub)
    # --- build theirs (one extension) ---
    ext_t = None
    if not args.no_theirs:
        srcs = {f: open(os.path.join(HERE, 'theirs', f)).read() for f in os.listdir(os.path.join(HERE, 'theirs')) if f.endswith('.cu')}
        fam_insts, ol_cfgs = {}, []
        for (layer, m) in SHAPES:
            for v in THEIRS.get((layer, m), []):
                if ONLY and v['name'] not in ONLY:
                    continue
                if v['fam'] == 'olayer':
                    if v['inst'] not in ol_cfgs:
                        ol_cfgs.append(v['inst'])
                else:
                    lst = fam_insts.setdefault(v['fam'], [])
                    if v['inst'] not in lst:
                        lst.append(v['inst'])
        if fam_insts or ol_cfgs:
            ext_t = p40_build_theirs(srcs, fam_insts, ol_cfgs, 'smc_theirs')
    t1 = time.time()
    # --- build our rd variants ---
    rd_insts = []
    for (layer, m) in SHAPES:
        for v in RD_VARIANTS.get((layer, m), []):
            if ONLY and v[0] not in ONLY:
                continue
            if v[1] not in rd_insts:
                rd_insts.append(v[1])
    ext_r = p40r_build(open(ROOT + '/src/rd.cu').read(), rd_insts, 'smc_rd') if rd_insts else None
    t2 = time.time()
    # --- our current routes (v52 CANDS for these shapes, tuner timing disabled) ---
    st = None
    if not args.no_ours:
        sub.CANDS = {k: v for k, v in OURS_CUR.items() if k in SHAPES}
        sub._time = lambda graphs, reps=45: [0.0] * len(graphs)
        st = sub.prepare(W)
    t3 = time.time()
    print(f"GPU {torch.cuda.get_device_name()} | build theirs {t1 - t0:.0f}s rd {t2 - t1:.0f}s ours-prepare {t3 - t2:.0f}s", flush=True)
    z = torch.zeros(1, device='cuda')
    gfix = graph(lambda: z.add_(1))
    comp_cache = {}
    for (layer, m) in SHAPES:
        w = W[layer]
        if layer == 'unpooler' and m <= 8:
            w = w[:1024]
        w = w.contiguous()
        n, K = w.shape
        data = ref.generate_input(m, layer, seed=7)
        if layer == 'unpooler' and m <= 8:
            assert data['config']['n'] == 1024
        x = data['x']
        xo = onehot_x(m, K, 11)
        refo = (xo.double() @ w.double().t()).to(torch.bfloat16)
        keep, fns, names, infos = [], [], [], []
        dummy = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')

        def add(name, fn, q=None, info=''):
            o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
            oo = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
            try:
                rc = fn(x, o)
                torch.cuda.synchronize()
                if rc not in (None, 0):
                    raise RuntimeError(f'rc {rc}')
                ok, msg = ref.check_implementation(data, o, W)
                fn(xo, oo); torch.cuda.synchronize()
                exact = bool(torch.equal(oo, refo))
            except Exception as e:
                print(f"  {layer} m={m} {name}: FAILED {str(e)[:200]}", flush=True)
                return
            extra = q() if q else ''
            print(f"  {layer} m={m} {name}: check {ok} ({msg[:60]}) onehot-exact {exact} {extra} {info}", flush=True)
            if not (ok and exact):
                return
            keep.extend([o, oo])
            fns.append(lambda o=o: fn(x, o)); names.append(name)
        # theirs
        for v in ([] if args.no_theirs else THEIRS.get((layer, m), [])):
            if ONLY and v['name'] not in ONLY:
                continue
            if v['fam'] == 'olayer':
                wpk = p40_olayer_pack(w)
                cid = ol_cfgs.index(v['inst'])
                keep.append(wpk)
                add(v['name'], lambda xx, oo, cid=cid, wpk=wpk: p40_launch_olayer(ext_t, cid, wpk, xx, oo),
                    lambda cid=cid, wpk=wpk: f"regs {p40_launch_olayer(ext_t, cid, wpk, x, torch.empty((m, n), dtype=torch.bfloat16, device='cuda'), 1) // 10000}")
                continue
            sp = p40_pack(w, v['fmt'], v['cfg'])
            keep.append(sp)
            iid = fam_insts[v['fam']].index(v['inst'])
            add(v['name'], lambda xx, oo, iid=iid, sp=sp, fam=v['fam']: p40_launch_theirs(ext_t, fam, iid, sp, xx, oo),
                lambda iid=iid, sp=sp, fam=v['fam'], dummy=dummy: f"regs {p40_launch_theirs(ext_t, fam, iid, sp, x, dummy, 2) // 1000} occ {p40_launch_theirs(ext_t, fam, iid, sp, x, dummy, 1)}",
                f"esc max/warp {sp['max_esc']}")
        # ours (current routes)
        if st is not None:
            for ch in OURS_CUR.get((layer, m), []):
                nm = 'cur' + str(ch).replace(' ', '').replace("'", '')
                if ONLY and nm not in ONLY and 'cur' not in ONLY:
                    continue
                add(nm, lambda xx, oo, ch=ch: sub._run(st, layer, ch, xx, oo))
        # rd variants
        if ext_r is not None:
            if (layer, n) not in comp_cache:
                comp_cache[(layer, n)] = sub.compress_bf16(w)
            comp = comp_cache[(layer, n)]
            S, KB = comp['S'], comp['KB']
            rows, cols, hb, lb = comp['rows'].cpu(), comp['cols'].cpu(), comp['hb'].cpu(), comp['lb'].cpu()
            for name, inst in RD_VARIANTS.get((layer, m), []):
                if ONLY and name not in ONLY:
                    continue
                mt, stg, wk, cs, kuc, code = inst
                wr = p40r_wr(code)
                key = (layer, n, wk, cs, wr)
                if key not in comp_cache:
                    comp_cache[key] = (p40r_units(comp['units'], S, KB, wk, cs, wr),
                                       p40r_records(S, KB, wk, cs, wr, rows, cols, hb, lb, sub._records).cuda())
                ust, esc = comp_cache[key]
                iid = rd_insts.index(inst)
                add(name, lambda xx, oo, iid=iid, ust=ust, esc=esc: p40r_launch(ext_r, iid, ust, xx, oo, esc, KB, comp['base'], 0),
                    lambda iid=iid, ust=ust, esc=esc: (lambda r, c, o6: f"regs {r // 1000} local {r % 1000} cta/sm {c} occ {o6}")(
                        p40r_launch(ext_r, iid, ust, x, dummy, esc, KB, comp['base'], 2),
                        p40r_launch(ext_r, iid, ust, x, dummy, esc, KB, comp['base'], 3),
                        p40r_launch(ext_r, iid, ust, x, dummy, esc, KB, comp['base'], 6)),
                    f"code {code}")
        if args.no_time or not fns:
            continue
        gs = [graph(f) for f in fns]
        allts = []
        with open('/work/.gpu.lock', 'w') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            for rnd in range(args.rounds):
                ts = tg(gs + [gfix], args.reps)
                allts.append([t - ts[-1] for t in ts[:-1]])
        med = [statistics.median(c) for c in zip(*allts)]
        spread = [max(c) - min(c) for c in zip(*allts)]
        order = sorted(range(len(names)), key=lambda i: med[i])
        print(f"SUMMARY {layer} m={m} ({args.rounds}x{args.reps}): " + " | ".join(f"{names[i]} {med[i]:.2f}" for i in order), flush=True)
        for i in order:
            print(f"  T {layer} m={m} {names[i]:40s} {med[i]:6.2f}  (spread {spread[i]:.2f})", flush=True)
        del gs
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
