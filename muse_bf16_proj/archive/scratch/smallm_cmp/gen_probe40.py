# probe40 (H200 check run): the public entry's small-m kernels (MIT, Nathen Fernandes; measurement only) vs our rd
# variants with the new options (src/rd.cu: WR, no order points, late escape load, owner cluster sum, next-early,
# x before decode, explicit launch-bounds min blocks) vs current-route anchors, on o m=1/8/16/32, unpooler (N=1024)
# m=1/8 and qkv m=1/8/16. probe/probe40.py = sub_v52.py + _probe40() at the start of prepare(); CANDS is then cleared
# and the main extension is not built, so kernel_fn falls back to cuBLAS (the run only exists for its P40 lines).
# Also writes scratch/smallm_cmp/probe40_local.py (same, but timing takes /work/.gpu.lock) for the local dry run.
# usage: python3 scratch/smallm_cmp/gen_probe40.py
import os, re, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
here = os.path.dirname(os.path.abspath(__file__)) + '/'
sys.path.insert(0, here)
s = open(root + 'sub_v52.py').read()
assert s.startswith('# okc: problem=muse_bf16_proj\n')
# the probe never builds the main extension (kernel_fn falls back to cuBLAS): drop its source to keep the file small
i0 = s.index('CUDA_SRC = r"""')
i1 = s.index('"""', i0 + len('CUDA_SRC = r"""')) + 3
s = s[:i0] + 'CUDA_SRC = ""   # (probe40: main extension not built)' + s[i1:]
srcs = {f: open(here + 'theirs/' + f).read() for f in sorted(os.listdir(here + 'theirs')) if f.endswith('.cu')}
rd_cu = open(root + 'src/rd.cu').read()
sk15_cu = open(root + 'src/sk15.cu').read()
mk_cu = open(root + 'src/mk.cu').read()


def body(path, start):
    t = open(here + path).read()
    return t[t.index(start):]


port = body('theirs_port.py', 'P40_ESC_CAP = 32')
rdl = body('rdl.py', 'def p40r_code(')
anchors = body('anchors.py', 'def p40a_trim(')
var = open(here + 'variants.py').read()
var = var.replace('from rdl import p40r_code as C\n', 'C = p40r_code\n')

probe = r'''

# ================================================================================================================
# probe40 (measurement only). P40 lines = cold-L2 CUDA-graph replay times on this GPU (graph time minus a tiny
# graph's time; judge ~= t + 1.3 us) of
#   T_*   the public entry's own kernels and packing for these shapes (Nathen Fernandes, muse_bf16_proj v18, MIT
#         License, Copyright (c) 2026 Nathen Fernandes), plus knob variants of THEIR kernels (opt bits etc.);
#   rd_*  our rd kernel (src/rd.cu) with the new options; rd_* names encode the config (see P40_VARIANTS below);
#   cur_* our current non-rd routes (sk15, mke) as anchors; cublas = torch.mm.
# Line format: P40 lay m name median [min-max of the round medians] info (theirs: r regs o occupancy; rd: r regs/local
# bytes c CTAs per SM). Every timed config passed: rel-L2 vs FP64 < 5e-3, probe rows and one-hot rows bit-exact;
# rejected / failed configs get their own line. Names: scratch/smallm_cmp/variants.py (THEIRS, RD_VARIANTS, ANCHORS).
# ================================================================================================================
P40_SRC = @@SRCS@@
P40_RD_CU = @@RDCU@@
P40_SK15_CU = @@SK15@@
P40_MK_CU = @@MK@@
P40_TIMING_LOCK = None    # local testing hook: context-manager factory serializing GPU timing (None on the judge)
P40_BUDGET_S = 240        # stop starting new shapes after this many seconds (prepare() has 300 s on the judge)
P40_ANCHOR_BUDGET_S = 45  # build the (slow, ~55 s, torch) anchor extension only if the main build finished before this
P40_ROUNDS, P40_REPS = 11, 61
P40_SHAPES = [('o', 8), ('qkv_gate', 16), ('o', 1), ('o', 16), ('unpooler', 1), ('unpooler', 8), ('qkv_gate', 1),
              ('qkv_gate', 8), ('o', 32)]

@@PORT@@

@@RDL@@

@@ANCHORS@@

# ---- configurations (scratch/smallm_cmp/variants.py) ----
@@VAR@@


def p40_build_all(name, fam_insts, ol_cfgs, rd_insts):
    """Their kernels and our rd instances in one pybind11-only extension (fast build)."""
    parts, decls, funcs = [], ['#include <pybind11/pybind11.h>\n#include <stdint.h>\n'], []
    for fam, insts in fam_insts.items():
        fname, launch_t, fn, struct = P40_FAMILIES[fam]
        src = P40_SRC[fname]
        if struct:
            src = re.sub(r'\b' + struct + r'\b', 'P40' + fam + struct, src)
        parts.append(_p40_set_cases(src, launch_t, insts))
        decls.append(_P40_SM_DECL.format(fn=fn))
        funcs.append(fn)
    if ol_cfgs:
        parts.append(_p40_olayer_src(P40_SRC['b2o_OLAYER_CUDA.cu'], ol_cfgs))
        decls.append('int r3_o32_o_direct_a_ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n')
        funcs.append('r3_o32_o_direct_a_ol_launch')
    parts.append(p40r_source(P40_RD_CU, rd_insts))
    decls.append(P40R_DECL)
    funcs.append('p40r_rd')
    src = '\n'.join(parts)
    nm = name + '_' + hashlib.sha256(src.encode()).hexdigest()[:10]
    return load_inline(nm, ''.join(decls), cuda_sources=src, functions=funcs,
                       extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


def _probe40(dev, weights):
    try:
        _probe40_body(dev, weights)
    except Exception as e:
        print(f"P40 error: {type(e).__name__}: {str(e)[-400:]}", flush=True)


def _probe40_body(dev, weights):
    import time, statistics
    t_start = time.time()
    theirs = {k: [v for v in THEIRS[k] if v['name'] in PROBE[k][0]] for k in P40_SHAPES}
    ours = {k: [(n, i) for n, i in RD_VARIANTS[k] if n in PROBE[k][1]] for k in P40_SHAPES}
    fam_insts, ol_cfgs, rd_insts = {}, [], []
    for k in P40_SHAPES:
        for v in theirs[k]:
            if v['fam'] == 'olayer':
                if v['inst'] not in ol_cfgs:
                    ol_cfgs.append(v['inst'])
            elif v['inst'] not in fam_insts.setdefault(v['fam'], []):
                fam_insts[v['fam']].append(v['inst'])
        for n, i in ours[k]:
            if i not in rd_insts:
                rd_insts.append(i)
    try:
        ext = p40_build_all('p40_all', fam_insts, ol_cfgs, rd_insts)
    except Exception as e:
        print(f"P40 build failed: {str(e)[-600:]}", flush=True)
        return
    t_built = time.time()
    props = torch.cuda.get_device_properties(dev)
    print(f"P40 GPU {props.name} sms={props.multi_processor_count} build {t_built - t_start:.0f}s "
          f"({sum(len(v) for v in fam_insts.values()) + len(ol_cfgs)} theirs + {len(rd_insts)} rd instances)", flush=True)
    ext_a = None
    if t_built - t_start < P40_ANCHOR_BUDGET_S:
        try:
            ext_a = p40a_build(P40_SK15_CU, P40_MK_CU, 'p40_anchor', with_mk=True)
            print(f"P40 anchors built {time.time() - t_built:.0f}s", flush=True)
        except Exception as e:
            print(f"P40 anchor build failed: {str(e)[-300:]}", flush=True)
    else:
        print("P40 anchors skipped (build budget)", flush=True)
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
    nodbg = torch.zeros(0, dtype=torch.int64, device=dev)
    comp_cache = {}
    for (layer, m) in P40_SHAPES:
        if time.time() - t_start > P40_BUDGET_S:
            print("P40 budget exhausted", flush=True)
            break
        w = weights[layer]
        if layer == 'unpooler' and m <= 8:
            w = w[:1024]
        w = w.contiguous()
        n, K = w.shape
        gen = torch.Generator(device=dev).manual_seed(4040 + m)
        xf = torch.randn((m, K), generator=gen, device=dev)
        prow = [r for r in (3, 11, 29) if r < m]       # one power-of-two entry: the output row is a weight column
        for j, r in enumerate(prow):
            xf[r] = 0; xf[r, (1234 + 777 * j) % K] = (-1) ** j * 2.0 ** (3 + j)
        x = xf.to(torch.bfloat16)
        refo = x.double() @ w.double().t()
        cols_ = torch.randperm(K, generator=gen, device=dev)[:m]
        xo = torch.zeros((m, K), device=dev)
        xo[torch.arange(m, device=dev), cols_] = 8.0
        xo = xo.to(torch.bfloat16)
        refx = (xo.double() @ w.double().t()).to(torch.bfloat16)
        dummy = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        keep, fns, names, infos = [dummy], [], [], []

        def add(name, fn, info=''):
            try:
                o = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                oo = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                rc = fn(x, o); torch.cuda.synchronize()
                if rc not in (None, 0):
                    raise RuntimeError(f"rc {rc}")
                err = float((o.double() - refo).norm() / refo.norm())
                prok = all(torch.equal(o[r], refo[r].to(torch.bfloat16)) for r in prow)
                fn(xo, oo); torch.cuda.synchronize()
                exact = bool(torch.equal(oo, refx)) and prok
                if not (err < 5e-3 and exact):
                    print(f"P40 {layer} m={m} {name} REJECTED err={err:.1e} exact={exact} {info}", flush=True)
                    return
                keep.extend([o, oo])
                fns.append(lambda o=o, fn=fn: fn(x, o)); names.append(name); infos.append(info)
            except Exception as e:
                print(f"P40 {layer} m={m} {name} failed: {str(e)[:200]}", flush=True)
        for v in theirs[(layer, m)]:
            if v['fam'] == 'olayer':
                wpk = p40_olayer_pack(w); keep.append(wpk)
                cid = ol_cfgs.index(v['inst'])
                add(v['name'], lambda xx, oo, cid=cid, wpk=wpk: p40_launch_olayer(ext, cid, wpk, xx, oo),
                    f"r{p40_launch_olayer(ext, cid, wpk, x, dummy, 1) // 10000}")
                continue
            try:
                sp = p40_pack(w, v['fmt'], v['cfg'], key=(layer, n))
            except AssertionError as e:
                print(f"P40 {layer} m={m} {v['name']} pack failed: {e}", flush=True)
                continue
            keep.append(sp)
            iid = fam_insts[v['fam']].index(v['inst'])
            add(v['name'], lambda xx, oo, iid=iid, sp=sp, fam=v['fam']: p40_launch_theirs(ext, fam, iid, sp, xx, oo),
                f"r{p40_launch_theirs(ext, v['fam'], iid, sp, x, dummy, 2) // 1000} o{p40_launch_theirs(ext, v['fam'], iid, sp, x, dummy, 1)}")
        if (layer, n) not in comp_cache:
            comp_cache[(layer, n)] = compress_bf16(w)
        comp = comp_cache[(layer, n)]
        S, KB, base = comp['S'], comp['KB'], comp['base']
        rows, cols, hb, lb = comp['rows'].cpu(), comp['cols'].cpu(), comp['hb'].cpu(), comp['lb'].cpu()
        for name, inst in ours[(layer, m)]:
            mt, st, wk, cs, kuc, code = inst
            wr = p40r_wr(code)
            key = (layer, n, wk, cs, wr)
            try:
                if key not in comp_cache:
                    comp_cache[key] = (p40r_units(comp['units'], S, KB, wk, cs, wr),
                                       p40r_records(S, KB, wk, cs, wr, rows, cols, hb, lb, _records).to(dev))
            except AssertionError as e:
                print(f"P40 {layer} m={m} {name} plan failed: {e}", flush=True)
                continue
            ust, esc = comp_cache[key]
            iid = rd_insts.index(inst)
            r2 = p40r_launch(ext, iid, ust, x, dummy, esc, KB, base, 2)
            add(name, lambda xx, oo, iid=iid, ust=ust, esc=esc: p40r_launch(ext, iid, ust, xx, oo, esc, KB, base, 0),
                f"r{r2 // 1000}/{r2 % 1000} c{p40r_launch(ext, iid, ust, x, dummy, esc, KB, base, 3)}")
        if ext_a is not None:
            for name, kind, a in ANCHORS.get((layer, m), []):
                try:
                    if kind == 'sk15':
                        G, R = a
                        ek = ('sk15', layer, n, G)
                        if ek not in comp_cache:
                            comp_cache[ek] = plan_sk15(S, KB, G, rows, cols, hb, lb).to(dev)
                        e_ = comp_cache[ek]
                        spc = S // G
                        add(name, lambda xx, oo, e_=e_, G=G, R=R, spc=spc: ext_a.sk15_run(comp['units'], xx, oo, e_, KB, spc, base, base, G, R, spc, 0, 0))
                    elif kind == 'mke':
                        MT, SPC, CL, R = a
                        e_ = plan_mk_linked(S, KB, SPC, CL, rows, cols, hb).to(dev)
                        keep.append(e_)
                        add(name, lambda xx, oo, e_=e_: ext_a.mk_run(comp['units'], xx, oo, e_, KB, S, base, MT, SPC, CL, R, base, 0, 1024, nodbg))
                except Exception as e:
                    print(f"P40 {layer} m={m} {name} failed: {str(e)[:200]}", flush=True)
        add('cublas', lambda xx, oo, w=w: (torch.mm(xx, w.t(), out=oo), None)[1])
        gs = [_graph(f) for f in fns]
        allts, fixed = [], []

        t_pre = time.time() - t_start

        def rounds():
            tg(gs + [gfix], P40_REPS)       # warm-up round (discarded): clocks ramp up after the CPU-only phases
            for rnd in range(P40_ROUNDS):
                ts = tg(gs + [gfix], P40_REPS)
                allts.append([t - ts[-1] for t in ts[:-1]])
                fixed.append(ts[-1])
        if P40_TIMING_LOCK is not None:
            with P40_TIMING_LOCK():
                rounds()
        else:
            rounds()
        cols_t = list(zip(*allts))
        med = [statistics.median(c) for c in cols_t]
        order = sorted(range(len(names)), key=lambda i: med[i])
        print(f"P40 {layer} m={m} fixed={statistics.median(fixed):.2f} {P40_ROUNDS}x{P40_REPS} t={t_pre:.0f}-{time.time() - t_start:.0f}s", flush=True)
        for i in order:
            print(f"P40 {layer[:3]} {m} {names[i]:24s}{med[i]:6.2f} [{min(cols_t[i]):.2f}-{max(cols_t[i]):.2f}] {infos[i]}", flush=True)
        del gs
    del keep
    torch.cuda.synchronize()
    print(f"P40 done {time.time() - t_start:.0f}s", flush=True)

'''
probe = probe.replace('@@SRCS@@', repr(srcs)).replace('@@RDCU@@', repr(rd_cu)).replace('@@SK15@@', repr(sk15_cu))
probe = probe.replace('@@MK@@', repr(mk_cu)).replace('@@PORT@@', port).replace('@@RDL@@', rdl).replace('@@ANCHORS@@', anchors)
probe = probe.replace('@@VAR@@', var)
pi = s.index('def prepare(weights: Weights):')
s = s[:pi] + probe.lstrip('\n') + '\n' + s[pi:]
old = 'def prepare(weights: Weights):\n    dev = weights["qkv_gate"].device\n'
assert s.count(old) == 1
s = s.replace(old, old + '    _probe40(dev, weights)\n    CANDS.clear()\n')
old2 = '    _get_ext()\n    # autotune'
assert s.count(old2) == 1
s = s.replace(old2, '    # autotune')
s = s.replace('load_inline("muse_proj_v52"', 'load_inline("muse_probe40"')
for imp in ('import re\n', 'import hashlib\n'):
    if imp not in s:
        s = s.replace('import os\n', 'import os\n' + imp, 1)
assert s.startswith('# okc: problem=muse_bf16_proj\n')
open(root + 'probe/probe40.py', 'w').write(s)
print('wrote probe/probe40.py', len(s))
loc = s.replace('P40_TIMING_LOCK = None    # local testing hook',
                'import contextlib, fcntl\n@contextlib.contextmanager\ndef P40_TIMING_LOCK():\n'
                '    with open("/work/.gpu.lock", "w") as f_:\n        fcntl.flock(f_, fcntl.LOCK_EX)\n        yield\n'
                '_P40_UNUSED = None    # local testing hook')
assert loc != s
open(here + 'probe40_local.py', 'w').write(loc)
print('wrote scratch/smallm_cmp/probe40_local.py', len(loc))
