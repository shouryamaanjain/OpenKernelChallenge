# probe32 (check run): the public CPSSM decodediet kernel (MIT, Nathen Fernandes) vs our rd at pooler / unpooler
# m = 16 on the judge GPU, plus rd bisect hybrids (rdx_kern.cu). probe/probe32.py = sub_v47.py + _probe32() called at
# the start of prepare(); CANDS is then cleared and the main extension is not built, so kernel_fn falls back to
# cuBLAS (the run only exists for the P32 log lines). usage: python3 scratch/cpssm_cmp/gen_probe32.py
import os
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
here = os.path.dirname(os.path.abspath(__file__)) + '/'
s = open(root + 'sub_v47.py').read()
assert s.startswith('# okc: problem=muse_bf16_proj\n')
theirs_cu = open(here + 'cpssm_theirs.cu').read()
rdx_cu = open(here + 'rdx_kern.cu').read()
port = open(here + 'cps_port.py').read()
port = port[port.index('import hashlib'):]          # drop the header comment (kept below in the probe header)

probe = r'''

# ================================================================================================================
# probe32 (measurement only): P32 lines = cold-L2 CUDA-graph replay times on this GPU of
#   - the public CPSSM "decodediet" kernel (Nathen Fernandes, muse_bf16_proj v18, MIT License, Copyright (c) 2026
#     Nathen Fernandes), with its own pooler / unpooler m = 16 configurations and packing (ported below), and
#   - our rd kernel (v47 CUDA_SRC) at D9 code 17 / 1 plus bisect hybrids (rdx: no-break loop, compile-time unit
#     count, 4-byte escape records loaded first).
# names: theirs = their route; theirs_rtshape = same kernel with runtime shapes; theirs_cp3 = 3-deep ring;
#   rd17 = rd D9 code 17 (d9 + CP2 ring, ST 2), rd1_st2 / rd1_st1 = D9 code 1 (register-direct, ST 2 / 1);
#   +nobrk = rdx copy of rd17 whose unrolled ST loop has no per-slot `if (n >= nu) break` (#pragma unroll 1 outer);
#   +ku16 = same with a compile-time unit count; +esc4first = 4-byte CPSSM escape entries, loaded before the W burst;
#   +cp3 = 3-deep cp.async ring; _wk4 = 4 K-warps per CTA (512 CTAs x 128 threads for the unpooler).
# Line format: P32 layer m=16 name t=median [min-max of 5 rounds] err probe regs cta/sm grid (CTAs x threads).
# ================================================================================================================
P32_THEIRS_CU = @@THEIRS@@
P32_RDX_CU = @@RDX@@
P32_TIMING_LOCK = None    # local testing hook: context-manager factory that serializes GPU timing (None on the judge)
P32_BUDGET_S = 200        # stop starting new layers after this many seconds (prepare() has 300 s on the judge)
P32_LAYERS = ('pooler', 'unpooler')

@@PORT@@

def _probe32(dev, weights):
    try:
        _probe32_body(dev, weights)
    except Exception as e:
        print(f"P32 error: {type(e).__name__}: {str(e)[-300:]}", flush=True)


def _probe32_body(dev, weights):
    import time, statistics
    t_start = time.time()
    REPS, ROUNDS = 31, 5
    T_INST = {'pool': (1, 2, 1, 2, 0, 0, 256, 0, 4096, 8192, 1, 8, 16, 1, 2),     # their pooler m=16 route
              'unp': (1, 2, 1, 2, 0, 0, 256, 0, 8192, 4096, 2, 4, 16, 1, 2),      # their unpooler m=16 route
              'rt': (1, 2, 1, 2, 0, 0, 256, 0, 0, 0, 0, 0, 0, 0, 2),               # same kernel, runtime shapes
              'pool3': (1, 2, 1, 2, 0, 0, 256, 0, 4096, 8192, 1, 8, 16, 1, 3)}    # their pooler route, 3-deep ring
    R_INST = {  # (kernel, MT, WK, RT, CP): rd::kern<MT, ST, WK, S, RT, D9, XJ, OB, CP>, rdx::kern<..., V, KUC>
        'rd17': ('rd::kern<2, 2, 8, 1, 1, 1, 0, 1, 2>', 2, 8, 1, 2),
        'rd1s2': ('rd::kern<2, 2, 8, 1, 1, 1, 0, 1, 0>', 2, 8, 1, 0),
        'rd1s1': ('rd::kern<2, 1, 8, 1, 1, 1, 0, 1, 0>', 2, 8, 1, 0),
        'rd17w4': ('rd::kern<2, 2, 4, 1, 1, 1, 0, 1, 2>', 2, 4, 1, 2),
    }
    X_INST = {
        'x8': ('rdx::kern<2, 2, 8, 1, 1, 1, 0, 1, 2, 8, 0>', 2, 8, 1, 2),
        'x0k16': ('rdx::kern<2, 2, 8, 1, 1, 1, 0, 1, 2, 0, 16>', 2, 8, 1, 2),
        'x3': ('rdx::kern<2, 2, 8, 1, 1, 1, 0, 1, 2, 3, 0>', 2, 8, 1, 2),
        'x11': ('rdx::kern<2, 2, 8, 1, 1, 1, 0, 1, 2, 11, 0>', 2, 8, 1, 2),
        'x3k16': ('rdx::kern<2, 2, 8, 1, 1, 1, 0, 1, 2, 3, 16>', 2, 8, 1, 2),
        'x8w4': ('rdx::kern<2, 2, 4, 1, 1, 1, 0, 1, 2, 8, 0>', 2, 4, 1, 2),
        'x11w4': ('rdx::kern<2, 2, 4, 1, 1, 1, 0, 1, 2, 11, 0>', 2, 4, 1, 2),
        'x3w4k16': ('rdx::kern<2, 2, 4, 1, 1, 1, 0, 1, 2, 3, 16>', 2, 4, 1, 2),
        'x8c3': ('rdx::kern<2, 2, 8, 1, 1, 1, 0, 1, 3, 8, 0>', 2, 8, 1, 3),
        'x3k16c3': ('rdx::kern<2, 2, 8, 1, 1, 1, 0, 1, 3, 3, 16>', 2, 8, 1, 3),
    }
    # (name, kind T theirs / R rd / X rdx, instance, cfg): theirs cfg (WR, WK, KU, S); ours (WK, escapes r16 | e4)
    RUNS = {
        'pooler': [('theirs', 'T', 'pool', (1, 8, 16, 1)), ('rd17', 'R', 'rd17', (8, 'r16')),
                   ('rd1_st2', 'R', 'rd1s2', (8, 'r16')), ('rd1_st1', 'R', 'rd1s1', (8, 'r16')),
                   ('rd17+nobrk', 'X', 'x8', (8, 'r16')), ('rd17+ku16', 'X', 'x0k16', (8, 'r16')),
                   ('rd17+esc4first', 'X', 'x3', (8, 'e4')), ('rd17+esc4first+nobrk', 'X', 'x11', (8, 'e4')),
                   ('rd17+esc4first+ku16', 'X', 'x3k16', (8, 'e4')), ('theirs_rtshape', 'T', 'rt', (1, 8, 16, 1)),
                   ('theirs_cp3', 'T', 'pool3', (1, 8, 16, 1)), ('rd17+nobrk+cp3', 'X', 'x8c3', (8, 'r16')),
                   ('rd17+esc4first+ku16+cp3', 'X', 'x3k16c3', (8, 'e4'))],
        'unpooler': [('theirs', 'T', 'unp', (2, 4, 16, 1)), ('rd17', 'R', 'rd17', (8, 'r16')),
                     ('rd17_wk4', 'R', 'rd17w4', (4, 'r16')), ('rd1_st2', 'R', 'rd1s2', (8, 'r16')),
                     ('rd1_st1', 'R', 'rd1s1', (8, 'r16')), ('rd17+nobrk', 'X', 'x8', (8, 'r16')),
                     ('rd17_wk4+nobrk', 'X', 'x8w4', (4, 'r16')), ('rd17_wk4+esc4first+nobrk', 'X', 'x11w4', (4, 'e4')),
                     ('rd17_wk4+esc4first+ku16', 'X', 'x3w4k16', (4, 'e4')), ('theirs_rtshape', 'T', 'rt', (2, 4, 16, 1)),
                     ('theirs_wr1wk4', 'T', 'rt', (1, 4, 16, 1))],
    }
    rd_src = CUDA_SRC[CUDA_SRC.index('// Register-direct GEMV / skinny GEMM for m <= 32'):]
    RX = dict(R_INST, **X_INST)
    t_keys, rx_keys = list(T_INST), list(RX)
    try:   # sequential: concurrent load_inline calls deadlocked in a local test
        ext_t = p32_build_theirs(P32_THEIRS_CU, [T_INST[k] for k in t_keys], 'p32_theirs')
        t_mid = time.time()
        ext_r = p32_build_rd(rd_src, [RX[k] for k in rx_keys], 'p32_rd', P32_RDX_CU)
    except Exception as e:
        print(f"P32 build failed: {str(e)[-300:]}", flush=True)
        return
    props = torch.cuda.get_device_properties(dev)
    print(f"P32 GPU {props.name} sms={props.multi_processor_count} compile theirs {t_mid - t_start:.0f}s ours {time.time() - t_mid:.0f}s", flush=True)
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
    keep = []
    for layer, runs in RUNS.items():
        if layer not in P32_LAYERS:
            continue
        if time.time() - t_start > P32_BUDGET_S:
            print("P32 budget exhausted", flush=True)
            break
        m = 16
        w = weights[layer].contiguous()
        n, K = w.shape
        gen = torch.Generator(device=dev).manual_seed(4242)
        xf = torch.randn((m, K), generator=gen, device=dev)
        prow = [3, 11]                       # one power-of-two entry: the output row is an exact weight column
        xf[3] = 0; xf[3, 1234] = 8.0
        xf[11] = 0; xf[11, 4321 % K] = -32.0
        x = xf.to(torch.bfloat16)
        refo = x.double() @ w.double().t()
        refp = refo[prow].to(torch.bfloat16)
        comp = compress_bf16(w)
        S, KB, base = comp['S'], comp['KB'], comp['base']
        rows, cols, hb, lb = comp['rows'].cpu(), comp['cols'].cpu(), comp['hb'].cpu(), comp['lb'].cpu()
        packs, fns, names, infos = {}, [], [], []
        for name, kind, ik, cfg in runs:
            try:
                o = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                if kind == 'T':
                    if cfg not in packs:
                        packs[cfg] = p32_pack_theirs(w, cfg)
                    sp = packs[cfg]
                    iid = t_keys.index(ik)
                    fn = (lambda iid=iid, sp=sp, o=o, cfg=cfg: p32_launch_theirs(ext_t, iid, sp, x, o, cfg))
                    regs = p32_launch_theirs(ext_t, iid, sp, x, o, cfg, 2)
                    occ = p32_launch_theirs(ext_t, iid, sp, x, o, cfg, 3)
                    wr_, wk_, ku_, s_ = cfg
                    geo = f"{n // (16 * wr_)}x{wr_ * wk_ * 32}"
                else:
                    ext_ = ext_r
                    iid = rx_keys.index(ik)
                    WK, ef = cfg
                    key = ('rd', WK, ef)
                    if key not in packs:
                        esc = plan_rd(S, KB, WK, 1, rows, cols, hb, lb) if ef == 'r16' else \
                            p32_rd_esc4(rows, cols, hb, base, S, KB, WK, perm_lane_elem)
                        packs[key] = (p32_rd_stream(comp['units'], S, KB, WK), esc.to(dev))
                    ust, esc = packs[key]
                    fn = (lambda ext_=ext_, iid=iid, ust=ust, esc=esc, o=o: ext_.p32_rd(iid, ust, x, o, esc, KB, base, 0))
                    regs = ext_.p32_rd(iid, ust, x, o, esc, KB, base, 2)
                    occ = ext_.p32_rd(iid, ust, x, o, esc, KB, base, 3)
                    geo = f"{n // 16}x{WK * 32}"
                rc = fn()
                torch.cuda.synchronize()
                if rc != 0:
                    raise RuntimeError(f"launch rc {rc}")
                err = float((o.double() - refo).norm() / refo.norm())
                exact = bool(torch.equal(o[prow], refp))
                keep.append(o)
                fns.append(fn); names.append(name)
                infos.append(f"err={err:.1e} probe={'exact' if exact else 'NOT-EXACT'} regs={regs // 1000} cta/sm={occ} grid={geo}")
            except Exception as e:
                print(f"P32 {layer} m=16 {name} failed: {str(e)[:160]}", flush=True)
        ob = torch.empty((m, n), dtype=torch.bfloat16, device=dev); keep.append(ob)
        fns.append(lambda w=w, ob=ob: torch.mm(x, w.t(), out=ob)); names.append('cublas'); infos.append('')
        gs = [_graph(f) for f in fns]
        allts, fixed = [], []

        def rounds():
            for rnd in range(ROUNDS):
                ts = tg(gs + [gfix], REPS)
                allts.append([t - ts[-1] for t in ts[:-1]])
                fixed.append(ts[-1])
        if P32_TIMING_LOCK is not None:
            with P32_TIMING_LOCK():
                rounds()
        else:
            rounds()
        cols_ = list(zip(*allts))
        print(f"P32 {layer} m=16 fixed={statistics.median(fixed):.2f}us reps={REPS}x{ROUNDS}", flush=True)
        for nm, c, inf in zip(names, cols_, infos):
            print(f"P32 {layer} m=16 {nm:28s} t={statistics.median(c):6.2f} [{min(c):.2f}-{max(c):.2f}] {inf}", flush=True)
        del gs
    del keep
    torch.cuda.synchronize()
    print(f"P32 done {time.time() - t_start:.0f}s", flush=True)

'''
probe = probe.replace('@@THEIRS@@', repr(theirs_cu)).replace('@@RDX@@', repr(rdx_cu)).replace('@@PORT@@', port)
pi = s.index('def prepare(weights: Weights):')
s = s[:pi] + probe.lstrip('\n') + '\n' + s[pi:]
# run the probe first thing in prepare(), then skip all tuning and the main-extension build (kernel_fn -> cuBLAS)
old = 'def prepare(weights: Weights):\n    dev = weights["qkv_gate"].device\n'
assert s.count(old) == 1
s = s.replace(old, old + '    _probe32(dev, weights)\n    CANDS.clear()\n')
old2 = '    _get_ext()\n    # autotune'
assert s.count(old2) == 1
s = s.replace(old2, '    # autotune')
s = s.replace('load_inline("muse_proj_v47"', 'load_inline("muse_probe32"')
assert s.startswith('# okc: problem=muse_bf16_proj\n')
open(root + 'probe/probe32.py', 'w').write(s)
print('wrote probe/probe32.py', len(s))
