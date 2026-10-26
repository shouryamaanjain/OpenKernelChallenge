# Local comparison: the public CPSSM decodediet kernel (theirs, MIT) vs our rd at pooler / unpooler m = 16.
# Correctness vs FP64 (reference.check_implementation: rel L2 + exact probe rows) and cold-L2 CUDA-graph timing
# (median of REPS replays, a tiny graph's time subtracted), all timing under the shared GPU lock.
# usage (in the okc container): python3 cmp.py [reps] [only=name1,name2]
import os, sys, time, statistics, fcntl, importlib.util
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = '/work/muse_bf16_proj'
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import reference as ref
from cps_port import *

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 31
ONLY = None
for a in sys.argv[2:]:
    if a.startswith('only='):
        ONLY = set(a[5:].split(','))
spec = importlib.util.spec_from_file_location('sub47', ROOT + '/sub_v47.py')
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)

# their template instances <FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, CP>
T_INST = {
    'T_pool': (1, 2, 1, 2, 0, 0, 256, 0, 4096, 8192, 1, 8, 16, 1, 2),    # their pooler m=16 route
    'T_unp': (1, 2, 1, 2, 0, 0, 256, 0, 8192, 4096, 2, 4, 16, 1, 2),     # their unpooler m=16 route
    'T_rt': (1, 2, 1, 2, 0, 0, 256, 0, 0, 0, 0, 0, 0, 0, 2),             # same kernel, runtime shapes (bisect)
    'T_pool_cp3': (1, 2, 1, 2, 0, 0, 256, 0, 4096, 8192, 1, 8, 16, 1, 3),  # their pooler route with a 3-deep ring
}
# ours: (kernel expression, MT, WK, RT, CP); rd::kern<MT, ST, WK, S, RT, D9, XJ, OB, CP>,
# rdx::kern<..., V, KUC> (rdx_kern.cu: V 1 escape load first, 2 4-byte XOR escapes, 4 W before x; KUC unroll-1 loop)
R_INST = {
    'rd17': ('rd::kern<2, 2, 8, 1, 1, 1, 0, 1, 2>', 2, 8, 1, 2),      # D9 code 17: d9 + CP2 ring, ST 2
    'rd1s2': ('rd::kern<2, 2, 8, 1, 1, 1, 0, 1, 0>', 2, 8, 1, 0),     # D9 code 1: register-direct, ST 2
    'rd1s1': ('rd::kern<2, 1, 8, 1, 1, 1, 0, 1, 0>', 2, 8, 1, 0),     # D9 code 1: register-direct, ST 1
    'rd17w4': ('rd::kern<2, 2, 4, 1, 1, 1, 0, 1, 2>', 2, 4, 1, 2),    # D9 code 17 with WK 4 (unpooler: KU 16)
    'x0': ('rdx::kern<2, 2, 8, 1, 1, 1, 0, 1, 2, 0, 0>', 2, 8, 1, 2),   # copy of rd17 (sanity)
    'x1': ('rdx::kern<2, 2, 8, 1, 1, 1, 0, 1, 2, 1, 0>', 2, 8, 1, 2),   # + escape load first
    'x2': ('rdx::kern<2, 2, 8, 1, 1, 1, 0, 1, 2, 2, 0>', 2, 8, 1, 2),   # + 4-byte XOR escapes
    'x3': ('rdx::kern<2, 2, 8, 1, 1, 1, 0, 1, 2, 3, 0>', 2, 8, 1, 2),   # 4-byte escapes, loaded first
    'x7': ('rdx::kern<2, 2, 8, 1, 1, 1, 0, 1, 2, 7, 0>', 2, 8, 1, 2),   # + W cp.async before x in the prologue
    'x3k16': ('rdx::kern<2, 2, 8, 1, 1, 1, 0, 1, 2, 3, 16>', 2, 8, 1, 2),   # x3 + unroll-1 loop, KU 16 (pooler)
    'x3k8': ('rdx::kern<2, 2, 8, 1, 1, 1, 0, 1, 2, 3, 8>', 2, 8, 1, 2),     # x3 + unroll-1 loop, KU 8 (unpooler WK 8)
    'x3w4': ('rdx::kern<2, 2, 4, 1, 1, 1, 0, 1, 2, 3, 0>', 2, 4, 1, 2),     # x3 with WK 4
    'x11': ('rdx::kern<2, 2, 8, 1, 1, 1, 0, 1, 2, 11, 0>', 2, 8, 1, 2),     # x3 + unroll-1 loop, runtime nu, no break
    'x8': ('rdx::kern<2, 2, 8, 1, 1, 1, 0, 1, 2, 8, 0>', 2, 8, 1, 2),       # rd17 + unroll-1 loop, runtime nu, no break
    'x0k16': ('rdx::kern<2, 2, 8, 1, 1, 1, 0, 1, 2, 0, 16>', 2, 8, 1, 2),   # rd17 + unroll-1 loop, KU 16
    'x3w4k16': ('rdx::kern<2, 2, 4, 1, 1, 1, 0, 1, 2, 3, 16>', 2, 4, 1, 2), # x3, WK 4, unroll-1 loop, KU 16 (unpooler)
    'x11w4': ('rdx::kern<2, 2, 4, 1, 1, 1, 0, 1, 2, 11, 0>', 2, 4, 1, 2),   # x11 with WK 4 (unpooler)
    'x8w4': ('rdx::kern<2, 2, 4, 1, 1, 1, 0, 1, 2, 8, 0>', 2, 4, 1, 2),     # rd17 + no-break loop, WK 4 (unpooler)
    'x8c3': ('rdx::kern<2, 2, 8, 1, 1, 1, 0, 1, 3, 8, 0>', 2, 8, 1, 3),     # rd17 + no-break loop, 3-deep ring
    'x3k16c3': ('rdx::kern<2, 2, 8, 1, 1, 1, 0, 1, 3, 3, 16>', 2, 8, 1, 3), # x3_ku16 with a 3-deep ring
}
# per layer: (name, kind, instance key, cfg)   cfg: theirs (WR, WK, KU, S); ours (WK, escape format 'r16' | 'e4')
RUNS = {
    'pooler': [('theirs', 'T', 'T_pool', (1, 8, 16, 1)), ('theirs_rtshape', 'T', 'T_rt', (1, 8, 16, 1)),
               ('rd17', 'R', 'rd17', (8, 'r16')), ('rd1_st2', 'R', 'rd1s2', (8, 'r16')), ('rd1_st1', 'R', 'rd1s1', (8, 'r16')),
               ('x0_copy', 'R', 'x0', (8, 'r16')), ('x1_escfirst', 'R', 'x1', (8, 'r16')), ('x2_esc4', 'R', 'x2', (8, 'e4')),
               ('x3_esc4first', 'R', 'x3', (8, 'e4')), ('x7_+wfirst', 'R', 'x7', (8, 'e4')), ('x3_ku16', 'R', 'x3k16', (8, 'e4')),
               ('x11_nobrk', 'R', 'x11', (8, 'e4')), ('x8_rd17nobrk', 'R', 'x8', (8, 'r16')), ('x0_ku16', 'R', 'x0k16', (8, 'r16')),
               ('theirs_cp3', 'T', 'T_pool_cp3', (1, 8, 16, 1)), ('x8_cp3', 'R', 'x8c3', (8, 'r16')),
               ('x3_ku16_cp3', 'R', 'x3k16c3', (8, 'e4'))],
    'unpooler': [('theirs', 'T', 'T_unp', (2, 4, 16, 1)), ('theirs_rtshape', 'T', 'T_rt', (2, 4, 16, 1)),
                 ('theirs_wr1wk8', 'T', 'T_rt', (1, 8, 8, 1)), ('theirs_wr1wk4', 'T', 'T_rt', (1, 4, 16, 1)),
                 ('rd17', 'R', 'rd17', (8, 'r16')), ('rd17_wk4', 'R', 'rd17w4', (4, 'r16')), ('rd1_st2', 'R', 'rd1s2', (8, 'r16')),
                 ('rd1_st1', 'R', 'rd1s1', (8, 'r16')), ('x1_escfirst', 'R', 'x1', (8, 'r16')), ('x3_esc4first', 'R', 'x3', (8, 'e4')),
                 ('x7_+wfirst', 'R', 'x7', (8, 'e4')), ('x3_ku8', 'R', 'x3k8', (8, 'e4')), ('x3_wk4', 'R', 'x3w4', (4, 'e4')),
                 ('x3_wk4_ku16', 'R', 'x3w4k16', (4, 'e4')), ('x11_wk4_nobrk', 'R', 'x11w4', (4, 'e4')),
                 ('x8_wk4_nobrk', 'R', 'x8w4', (4, 'r16')), ('x8_wk8_nobrk', 'R', 'x8', (8, 'r16'))],
}
ROUNDS = int(os.environ.get('ROUNDS', '3'))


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


def main():
    t0 = time.time()
    t_keys = list(T_INST)
    r_keys = list(R_INST)
    text = ext_t = ext_r = None
    ext_t = p32_build_theirs(open(HERE + '/cpssm_theirs.cu').read(), [T_INST[k] for k in t_keys], 'cmp_theirs')
    t1 = time.time()
    ext_r = p32_build_rd(open(ROOT + '/src/rd.cu').read(), [R_INST[k] for k in r_keys], 'cmp_rd',
                          extra_src=open(HERE + '/rdx_kern.cu').read())
    t2 = time.time()
    print(f"GPU {torch.cuda.get_device_name()} | compile theirs {t1 - t0:.0f}s ours {t2 - t1:.0f}s", flush=True)
    W = ref.generate_weights(ref.WEIGHTS_SEED)
    z = torch.zeros(1, device='cuda')
    gfix = graph(lambda: z.add_(1))
    keep = []
    for layer, runs in RUNS.items():
        m = 16
        w = W[layer].contiguous()
        n, K = w.shape
        data = ref.generate_input(m, layer, seed=7)
        x = data['x']
        refo = x.double() @ w.double().t()
        prow = ref.probe_rows(x)
        comp = sub.compress_bf16(w)
        S, KB = comp['S'], comp['KB']
        rows, cols, hb, lb = comp['rows'].cpu(), comp['cols'].cpu(), comp['hb'].cpu(), comp['lb'].cpu()
        packs = {}
        fns, names = [], []
        for name, kind, ik, cfg in runs:
            if ONLY and name not in ONLY:
                continue
            o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
            if kind == 'T':
                if cfg not in packs:
                    packs[cfg] = p32_pack_theirs(w, cfg)
                sp = packs[cfg]
                iid = t_keys.index(ik)
                fn = (lambda iid=iid, sp=sp, o=o, cfg=cfg: p32_launch_theirs(ext_t, iid, sp, x, o, cfg))
                q = lambda qq, iid=iid, sp=sp, o=o, cfg=cfg: p32_launch_theirs(ext_t, iid, sp, x, o, cfg, qq)
                info = f"esc max/warp {sp['max_esc']} total {sp['n_esc']}"
                keep += [sp]
            else:
                WK, ef = cfg
                key = ('rd', WK, ef)
                if key not in packs:
                    if ef == 'r16':
                        esc = sub.plan_rd(S, KB, WK, 1, rows, cols, hb, lb).cuda()
                    else:
                        esc = p32_rd_esc4(rows, cols, hb, comp['base'], S, KB, WK, sub.perm_lane_elem).cuda()
                    packs[key] = (p32_rd_stream(comp['units'], S, KB, WK), esc)
                ust, esc = packs[key]
                iid = r_keys.index(ik)
                fn = (lambda iid=iid, ust=ust, esc=esc, o=o: ext_r.p32_rd(iid, ust, x, o, esc, KB, comp['base'], 0))
                q = lambda qq, iid=iid, ust=ust, esc=esc, o=o: ext_r.p32_rd(iid, ust, x, o, esc, KB, comp['base'], qq)
                info = f"esc recs {int(rows.numel())} ({ef})"
            rc = fn()
            torch.cuda.synchronize()
            assert rc == 0, (name, rc)
            ok, msg = ref.check_implementation(data, o, W)
            err = float((o.double() - refo).norm() / refo.norm())
            pr = float((o[prow].double() - refo[prow].to(torch.bfloat16).double()).abs().max()) if len(prow) else -1
            regs = q(2)
            occ = q(3)
            sm_dyn = q(4) if kind == 'T' else q(5)
            print(f"  {layer} {name}: regs {regs // 1000} local {regs % 1000} CTA/SM {occ} dyn smem {sm_dyn} | "
                  f"err {err:.2e} probe-row maxdiff {pr:.1e} | check {ok}: {msg[:90]} | {info}", flush=True)
            keep.append(o)
            fns.append(fn); names.append(name)
        ob = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep.append(ob)
        fns.append(lambda: torch.mm(x, w.t(), out=ob)); names.append('cublas')
        gs = [graph(f) for f in fns]
        allts = []
        lk = open('/work/.gpu.lock', 'w')
        fcntl.flock(lk, fcntl.LOCK_EX)
        tsl = [tg(gs + [gfix], REPS) for rnd in range(ROUNDS)]
        lk.close()
        for rnd, ts in enumerate(tsl):
            allts.append([t - ts[-1] for t in ts[:-1]])
            print(f"{layer} m={m} round {rnd} (reps {REPS}, fixed {ts[-1]:.2f}): " + " | ".join(f"{nm} {t - ts[-1]:.2f}" for nm, t in zip(names, ts[:-1])), flush=True)
        med = [statistics.median(c) for c in zip(*allts)]
        print(f"SUMMARY {layer} m={m} median of {ROUNDS} rounds: " + " | ".join(f"{nm} {t:.2f}" for nm, t in zip(names, med)), flush=True)
        del gs
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
