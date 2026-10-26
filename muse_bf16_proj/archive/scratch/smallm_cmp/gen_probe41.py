# probe41 (H200 check run, short): o m=1/16 and router m=8/16. The public kernels (V18S o m=1, m16trace next_early
# o m=16, routertail router m=8/16; MIT, Nathen Fernandes; measurement only) vs our current routes and the new options
# (rd XJ 3 / OPD / NEOP for o m=16; rrt OPT 9/11/1/8 for the router). probe/probe41.py = sub_v55.py + _probe41() at the
# start of prepare(); CANDS cleared and the main extension not built, so kernel_fn falls back to cuBLAS.
# Output is small (~5 KB) and ends with one summary line per shape (P41S). Ours are named by their CANDS tuples.
# Also writes scratch/smallm_cmp/probe41_local.py (timing under /work/.gpu.lock) for the local dry run.
# usage: python3 scratch/smallm_cmp/gen_probe41.py
import os
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
here = os.path.dirname(os.path.abspath(__file__)) + '/'
s = open(root + 'sub_v55.py').read()
assert s.startswith('# okc: problem=muse_bf16_proj\n')
i0 = s.index('CUDA_SRC = r"""')
i1 = s.index('"""', i0 + len('CUDA_SRC = r"""')) + 3
s = s[:i0] + 'CUDA_SRC = ""   # (probe41: main extension not built)' + s[i1:]
srcs = {f: open(here + 'theirs/' + f).read() for f in ('V18S_CUDA_TEMPLATE.cu', 'm16trace_o.cu', 'rt__CUDA.cu')}
rd_cu = open(root + 'src/rd.cu').read()


def body(path, start, end=None):
    t = open(here + path).read()
    t = t[t.index(start):]
    return t[:t.index(end)] if end else t


port = body('theirs_port.py', 'P40_ESC_CAP = 32')
rdl = body('rdl.py', 'def p40r_code(')

probe = r'''

# ================================================================================================================
# probe41 (measurement only): cold-L2 CUDA-graph replay medians on this GPU (graph minus a tiny graph; judge ~= t + 1.3)
#   T_*        the public entry's kernels with their own packing (Nathen Fernandes, muse_bf16_proj v18, MIT License,
#              Copyright (c) 2026 Nathen Fernandes); T_*_dup = A/A duplicate (noise), T_*_wr1 / _opt6 = their knobs
#   rd,...     our ("rd", MT, ST, WK, CS, code) candidate, rrt,... our ("rrt", CS, WK, P) candidate (P bits 8+ = OPT)
# Every timed config passed: rel-L2 vs FP64 (5e-3; router 1e-4), probe / one-hot rows bit-exact.
# Detail lines: P41 shape name median [min-max of round medians]; last: P41S summary lines.
# ================================================================================================================
P41_SRC = @@SRCS@@
P41_RD_CU = @@RDCU@@
P41_TIMING_LOCK = None    # local testing hook: context-manager factory serializing GPU timing (None on the judge)
P41_ROUNDS, P41_REPS = 15, 61

@@PORT@@

@@RDL@@


def _v18s41(opt, ntmax, cfg):
    wr, wk, ku, s_ = cfg
    return (1, 1, 1, 2, 0, 0, ntmax, 0, 8192, 1024, wr, wk, ku, s_, opt)


P41_THEIRS = {
    ('o', 1): [('T_o1', 'v18s', _v18s41(7, 1024, (4, 8, 2, 1)), (4, 8, 2, 1)), ('T_o1_dup', 'v18s', _v18s41(7, 1024, (4, 8, 2, 1)), (4, 8, 2, 1)),
               ('T_o1_opt6', 'v18s', _v18s41(6, 1024, (4, 8, 2, 1)), (4, 8, 2, 1)), ('T_o1_wr1', 'v18s', _v18s41(7, 256, (1, 8, 2, 1)), (1, 8, 2, 1))],
    ('o', 16): [('T_o16', 'm16t', (1, 2, 1, 1, 0, 0, 256, 0, 8192, 1024, 2, 4, 4, 1, 7, 1), (2, 4, 4, 1)),
                ('T_o16_dup', 'm16t', (1, 2, 1, 1, 0, 0, 256, 0, 8192, 1024, 2, 4, 4, 1, 7, 1), (2, 4, 4, 1)),
                ('T_o16_wr1', 'm16t', (1, 2, 1, 1, 0, 0, 128, 0, 8192, 1024, 1, 4, 4, 1, 7, 1), (1, 4, 4, 1))],
    ('router', 8): [('T_rt8', 'rt', None, None), ('T_rt8_dup', 'rt', None, None)],
    ('router', 16): [('T_rt16', 'rt', None, None), ('T_rt16_dup', 'rt', None, None)],
}
# ours: rd (MT, ST, WK, CS, KUC, code) / rrt (S, WK, P, OPT); 'cur' = current v55 candidates
P41_OURS = {
    ('o', 1): [('rd', (1, 2, 8, 1, 2, 2149), 'cur'), ('rd', (1, 2, 8, 1, 2, 101), ''), ('rd', (1, 2, 8, 1, 2, 229), ''),
               ('rd', (1, 2, 8, 1, 2, 4197), ''), ('rd', (1, 2, 8, 1, 2, 5351), ''), ('rd', (1, 1, 4, 1, 4, 37), '')],
    ('o', 16): [('rd', (2, 1, 4, 1, 4, 1123), 'cur'), ('rd', (2, 1, 4, 1, 4, 131683), ''), ('rd', (2, 1, 4, 1, 4, 133731), ''),
                ('rd', (2, 1, 4, 1, 4, 918051), ''), ('rd', (2, 1, 4, 1, 4, 920099), ''), ('rd', (2, 1, 4, 1, 4, 1571), ''),
                ('rd', (2, 2, 4, 1, 4, 49), '')],
    ('router', 8): [('rrt', (16, 8, 8, 0), 'cur'), ('rrt', (16, 8, 1, 0), 'cur'), ('rrt', (16, 8, 4, 0), ''), ('rrt', (16, 8, 4, 9), ''),
                    ('rrt', (16, 8, 4, 11), ''), ('rrt', (16, 8, 4, 1), ''), ('rrt', (16, 8, 4, 8), ''), ('rrt', (16, 8, 8, 9), '')],
    ('router', 16): [('rrt', (16, 8, 4, 0), 'cur'), ('rrt', (16, 8, 1, 0), 'cur'), ('rrt', (16, 8, 4, 9), ''), ('rrt', (16, 8, 4, 11), ''),
                     ('rrt', (16, 8, 4, 1), ''), ('rrt', (16, 8, 4, 8), ''), ('rrt', (16, 8, 1, 1), '')],
}
P41_SHAPES = [('o', 1), ('router', 8), ('router', 16), ('o', 16)]


def _p41_name(kind, c):
    if kind == 'rd':
        return f"rd,{c[0]},{c[1]},{c[2]},{c[3]},{c[5]}"
    return f"rrt,{c[0]},{c[1]},{c[2] | (c[3] << 8)}"


def _probe41(dev, weights):
    try:
        _probe41_body(dev, weights)
    except Exception as e:
        print(f"P41 error: {type(e).__name__}: {str(e)[-400:]}", flush=True)


def _probe41_body(dev, weights):
    import time, statistics
    t0 = time.time()
    fam_insts, rd_insts, rt_insts = {}, [], []
    for k in P41_SHAPES:
        for nm, fam, inst, cfg in P41_THEIRS[k]:
            if fam != 'rt' and inst not in fam_insts.setdefault(fam, []):
                fam_insts[fam].append(inst)
        for kind, c, tag in P41_OURS[k]:
            if kind == 'rd' and c not in rd_insts:
                rd_insts.append(c)
            if kind == 'rrt':
                ri = (1 if k[1] <= 8 else 2, c[0], c[1], c[2], c[3])
                if ri not in rt_insts:
                    rt_insts.append(ri)
    parts, decls, funcs = [], ['#include <pybind11/pybind11.h>\n#include <stdint.h>\n'], []
    for fam, insts in fam_insts.items():
        fname, launch_t, fn, struct = P40_FAMILIES[fam]
        parts.append(_p40_set_cases(P41_SRC[fname], launch_t, insts))
        decls.append(_P40_SM_DECL.format(fn=fn)); funcs.append(fn)
    parts.append(p40r_source(P41_RD_CU, rd_insts) + p40t_source(rt_insts))
    decls += [P40R_DECL, P40T_DECL]; funcs += ['p40r_rd', 'p40t_rrt']
    parts.append(p40_rt_source(P41_SRC['rt__CUDA.cu']))
    decls.append(P40_RT_DECL); funcs.append('routertail_small')
    src = '\n'.join(parts)
    try:
        ext = load_inline('p41_all_' + hashlib.sha256(src.encode()).hexdigest()[:10], ''.join(decls), cuda_sources=src,
                          functions=funcs, extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'],
                          no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
    except Exception as e:
        print(f"P41 build failed: {str(e)[-500:]}", flush=True)
        return
    props = torch.cuda.get_device_properties(dev)
    print(f"P41 {props.name} build {time.time() - t0:.0f}s", flush=True)
    FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)

    def tg(gs, reps):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FL.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]

    zf = torch.zeros(1, device=dev)
    gfix = _graph(lambda: zf.add_(1))
    summary = []
    rt_their = rt_bu = None
    for (layer, m) in P41_SHAPES:
        router = layer == 'router'
        w = weights[layer].contiguous()
        n, K = w.shape
        gen = torch.Generator(device=dev).manual_seed(4141 + m)
        xf = torch.randn((m, K), generator=gen, device=dev)
        prow = [r for r in (3, 11) if r < m]
        for j, r in enumerate(prow):
            xf[r] = 0; xf[r, (1234 + 777 * j) % K] = (-1) ** j * 2.0 ** (3 + j)
        x = xf.to(torch.bfloat16)
        xo = torch.zeros((m, K), device=dev)
        xo[torch.arange(m, device=dev), torch.randperm(K, generator=gen, device=dev)[:m]] = 8.0
        xo = xo.to(torch.bfloat16)
        if router:
            hi = w.to(torch.bfloat16); lo = (w - hi.float()).to(torch.bfloat16)
            exact_w = hi.float() + lo.float()
            refo = x.double() @ w.double().t()
            refx = xo.float() @ exact_w.t()
            odt, tol = torch.float32, 1e-4
            if rt_their is None:
                rt_their = p40_rt_pack(w)
                rt_bu = torch.stack([bf16_units(hi), bf16_units(lo)], dim=2).reshape(16, 256, 2048).to(dev)
        else:
            refo = x.double() @ w.double().t()
            refx = (xo.double() @ w.double().t()).to(torch.bfloat16)
            odt, tol = torch.bfloat16, 5e-3
        dummy = torch.empty((m, n), dtype=odt, device=dev)
        keep, fns, names, tags = [dummy], [], [], []

        def add(name, fn, tag):
            try:
                o = torch.empty((m, n), dtype=odt, device=dev); oo = torch.empty((m, n), dtype=odt, device=dev)
                rc = fn(x, o); torch.cuda.synchronize()
                if rc not in (None, 0):
                    raise RuntimeError(f"rc {rc}")
                err = float((o.double() - refo).norm() / refo.norm())
                pr_ok = all(torch.equal(o[r], refo[r].to(odt)) for r in prow) if not router else True
                fn(xo, oo); torch.cuda.synchronize()
                ok = err < tol and pr_ok and bool(torch.equal(oo, refx))
                if not ok:
                    print(f"P41 {layer}{m} {name} REJECTED err={err:.1e}", flush=True); return
                keep.extend([o, oo]); fns.append(lambda o=o, fn=fn: fn(x, o)); names.append(name); tags.append(tag)
            except Exception as e:
                print(f"P41 {layer}{m} {name} failed: {str(e)[:150]}", flush=True)
        for nm, fam, inst, cfg in P41_THEIRS[(layer, m)]:
            if fam == 'rt':
                add(nm, lambda xx, oo: p40_rt_launch(ext, rt_their, xx, oo), 'T')
                continue
            sp = p40_pack(w, 'old', cfg, key=(layer, n))
            keep.append(sp)
            iid = fam_insts[fam].index(inst)
            add(nm, lambda xx, oo, iid=iid, sp=sp, fam=fam: p40_launch_theirs(ext, fam, iid, sp, xx, oo), 'T')
        if not router:
            comp = compress_bf16(w)
            S, KB, base = comp['S'], comp['KB'], comp['base']
            rows, cols, hb, lb = comp['rows'].cpu(), comp['cols'].cpu(), comp['hb'].cpu(), comp['lb'].cpu()
        ucache = {}
        for kind, c, tag in P41_OURS[(layer, m)]:
            name = _p41_name(kind, c)
            if kind == 'rd':
                mt, st_, wk, cs, kuc, code = c
                wr = p40r_wr(code)
                key = (wk, cs, wr)
                if key not in ucache:
                    ucache[key] = (p40r_units(comp['units'], S, KB, wk, cs, wr),
                                   p40r_records(S, KB, wk, cs, wr, rows, cols, hb, lb, _records).to(dev))
                ust, esc = ucache[key]
                iid = rd_insts.index(c)
                add(name, lambda xx, oo, iid=iid, ust=ust, esc=esc: p40r_launch(ext, iid, ust, xx, oo, esc, KB, base, 0), tag)
            else:
                s_, wk, p, o_ = c
                key = (s_, wk, bool(o_ & 4))
                if key not in ucache:
                    ucache[key] = p40t_units(rt_bu, s_, wk, rank_major=bool(o_ & 4))
                u = ucache[key]
                iid = rt_insts.index((1 if m <= 8 else 2, s_, wk, p, o_))
                add(name, lambda xx, oo, iid=iid, u=u: p40t_launch(ext, iid, u, xx, oo), tag)
        gs = [_graph(f) for f in fns]
        allts = []

        def rounds():
            tg(gs + [gfix], P41_REPS)          # warm-up (discarded)
            for rnd in range(P41_ROUNDS):
                ts = tg(gs + [gfix], P41_REPS)
                allts.append([t - ts[-1] for t in ts[:-1]])
        if P41_TIMING_LOCK is not None:
            with P41_TIMING_LOCK():
                rounds()
        else:
            rounds()
        cols_t = list(zip(*allts))
        med = [statistics.median(c_) for c_ in cols_t]
        order = sorted(range(len(names)), key=lambda i: med[i])
        for i in order:
            print(f"P41 {layer[0]}{m} {names[i]:22s}{med[i]:6.2f} [{min(cols_t[i]):.2f}-{max(cols_t[i]):.2f}]{' cur' if tags[i] == 'cur' else ''}", flush=True)
        th = [i for i in order if tags[i] == 'T']
        cu = [i for i in order if tags[i] == 'cur']
        ne = [i for i in order if tags[i] == '']
        summary.append(f"P41S {layer}{m}: T " + " ".join(f"{names[i]}={med[i]:.2f}" for i in th[:3])
                       + (f" | cur {names[cu[0]]}={med[cu[0]]:.2f}" if cu else "")
                       + " | new " + " ".join(f"{names[i]}={med[i]:.2f}" for i in ne[:3]))
        del gs
    print(f"P41 done {time.time() - t0:.0f}s", flush=True)
    for line in summary:
        print(line, flush=True)

'''
probe = probe.replace('@@SRCS@@', repr(srcs)).replace('@@RDCU@@', repr(rd_cu)).replace('@@PORT@@', port).replace('@@RDL@@', rdl)
pi = s.index('def prepare(weights: Weights):')
s = s[:pi] + probe.lstrip('\n') + '\n' + s[pi:]
old = 'def prepare(weights: Weights):\n    dev = weights["qkv_gate"].device\n'
assert s.count(old) == 1
s = s.replace(old, old + '    _probe41(dev, weights)\n    CANDS.clear()\n')
old2 = '    _get_ext()\n    # autotune'
assert s.count(old2) == 1
s = s.replace(old2, '    # autotune')
s = s.replace('load_inline("muse_proj_v55"', 'load_inline("muse_probe41"')
for imp in ('import re\n', 'import hashlib\n'):
    if imp not in s:
        s = s.replace('import os\n', 'import os\n' + imp, 1)
assert s.startswith('# okc: problem=muse_bf16_proj\n')
open(root + 'probe/probe41.py', 'w').write(s)
print('wrote probe/probe41.py', len(s))
loc = s.replace('P41_TIMING_LOCK = None    # local testing hook',
                'import contextlib, fcntl\n@contextlib.contextmanager\ndef P41_TIMING_LOCK():\n'
                '    with open("/work/.gpu.lock", "w") as f_:\n        fcntl.flock(f_, fcntl.LOCK_EX)\n        yield\n'
                '_P41_UNUSED = None    # local testing hook')
assert loc != s
open(here + 'probe41_local.py', 'w').write(loc)
print('wrote scratch/smallm_cmp/probe41_local.py', len(loc))
