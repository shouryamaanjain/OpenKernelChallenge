# agent_router4: rqz (cluster-free zck: 13-bit units, red.add + zeroing CTAs) vs zck (src/rq.cu, the current small-m
# picks) vs rts (uncompressed, cluster-free) at m = 8 / 16 / 32, judge-style timing (H100 locally).
# usage (container; wrap in flock): python scratch/agent_router4/test_rqz.py [m ...]
#   env RQZ="MT,S,WK,OPT,WR,MINB;..." ; ZC="MT,S,WK,P,OPT,WR,MINB;..." ; RTS="T,KBC,ABL,OPT;..." ; TL=1 ; CHECK_ONLY=1
from common4 import *
import common4, importlib.util
sys.path.insert(0, HERE)
from test_rtz import pack_rtz

spec = importlib.util.spec_from_file_location('subm', ROOT + '/' + os.environ.get('SUB', 'sub_v102s.py'))
SUBM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SUBM)   # host helpers only (pack_z13, split_nz); nothing runs at import


def parse(env, default, n):
    v = [tuple(int(a) for a in c.split(',')) for c in os.environ[env].split(';')] if os.environ.get(env) else default
    return [c for c in v if len(c) == n]


RQZ = parse('RQZ', [(1, 16, 8, 128, 1, 3), (1, 16, 8, 160, 1, 3), (1, 16, 4, 128, 2, 1),
                    (2, 16, 8, 128, 1, 3), (2, 16, 8, 160, 1, 3), (2, 16, 4, 128, 2, 1),
                    (4, 16, 8, 2432, 1, 2), (4, 16, 8, 2464, 1, 2), (4, 16, 4, 2432, 2, 1)], 6)
ZC = parse('ZC', [(1, 16, 8, 4, 4224, 1, 3), (2, 16, 8, 4, 136, 1, 3), (4, 16, 8, 8, 2432, 1, 3)], 7)
RTS = parse('RTS', [(8, 8, 0, 128), (16, 8, 0, 128), (32, 8, 0, 128)], 4)

CPP = """
void rqz_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl, int64_t MT, int64_t S, int64_t WK, int64_t OPT, int64_t WR, int64_t MINB, int64_t base_hi, int64_t base_lo);
void rq_zc_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P, int64_t OPT, int64_t WR, int64_t MINB, int64_t base_hi, int64_t base_lo);
void rts_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl, int64_t T, int64_t KBC, int64_t ABL, int64_t OPT);
"""


def cuda_source():
    s = '#define RQZ_LIST ' + ' '.join('RQZL(' + ', '.join(str(v) for v in c) + ')' for c in dict.fromkeys(RQZ)) + '\n'
    s += open(HERE + '/rqz.cu').read() + '\n'
    s += '#define RQ_ZC_LIST ' + ' '.join('X(' + ', '.join(str(v) for v in c) + ')' for c in dict.fromkeys(ZC)) + '\n'
    s += '#define RQ_F32_LIST\n#define RQ_Z1_LIST\n#define RQ_ZS_LIST\n'
    s += open(ROOT + '/src/rq.cu').read() + '\n'
    s += '#define RTS_LIST ' + ' '.join('RTSL(' + ', '.join(str(v) for v in c) + ')' for c in dict.fromkeys(RTS)) + '\n'
    s += open(HERE + '/rts.cu').read()
    return s


def zpack(S, WK, WR, opt, hi, lo, w):
    nz = not (opt & (64 | 128 | 8192))
    hn, ln = SUBM.split_nz(w) if nz else (hi, lo)
    return SUBM.pack_z13(hn, ln, S, WK, WR, not nz, bool(opt & 8192))


if __name__ == '__main__':
    ext = build('ar4_rqz', cuda_source(), CPP, ['rqz_run', 'rq_zc_run', 'rts_run'])
    ms = [int(a) for a in sys.argv[1:]] or [8, 16, 32]
    W, w, hi, lo = weights()
    PK = {}

    def pk(key, f):
        if key not in PK:
            PK[key] = f()
        return PK[key]

    SYNC = {}

    def sync(key):
        if key not in SYNC:
            SYNC[key] = (torch.zeros(4096, dtype=torch.int32, device='cuda'), torch.zeros(1024, dtype=torch.int32, device='cuda'))
        return SYNC[key]

    nol = torch.empty(0, dtype=torch.int64, device='cuda')

    def rqz_fn(c, tl=nol):
        MT, S, WK, OPT, WR, MINB = c
        def f(x, out):
            u, bh, bl = pk(('z', S, WK, WR, OPT & (64 | 128 | 8192)), lambda: zpack(S, WK, WR, OPT, hi, lo, w))
            ext.rqz_run(u, x, out, *sync(('rqz',) + c), tl, MT, S, WK, OPT, WR, MINB, bh, bl)
        return f

    def zc_fn(c):
        MT, CS, WK, P, OPT, WR, MINB = c
        def f(x, out):
            u, bh, bl = pk(('z', CS, WK, WR, OPT & (64 | 128 | 8192)), lambda: zpack(CS, WK, WR, OPT, hi, lo, w))
            ext.rq_zc_run(u, x, out, MT, CS, WK, P, OPT, WR, MINB, bh, bl)
        return f

    def rts_fn(c, tl=nol):
        return lambda x, out: ext.rts_run(pk('pkz', lambda: pack_rtz(hi, lo)), x, out, *sync(('rts',) + c), tl, *c)

    for m in ms:
        bk = 8 if m <= 8 else 16 if m <= 16 else 32
        lst = [(f'zck{c}', zc_fn(c)) for c in ZC if 8 * c[0] == bk]
        lst += [(f'rqz{c}', rqz_fn(c)) for c in RQZ if 8 * c[0] == bk]
        lst += [(f'rts{c}', rts_fn(c)) for c in RTS if c[0] == bk]
        named, keep = [], []
        for nm, fn in lst:
            try:
                if nm.startswith('zck') and eval(nm[3:])[4] & (512 | 1024):   # ablations (no cluster sum / no mma)
                    xx = ref.generate_input(m, 'router', seed=3)['x']; fn(xx, torch.empty((m, 256), device='cuda')); torch.cuda.synchronize()
                    ok, msg = True, 'ablation (not checked)'
                else:
                    ok, msg = check(fn, m)
            except Exception as e:
                ok, msg = False, str(e)[:300]
            print(f'  m={m} {nm}: {"OK" if ok else "FAIL"} {msg}', flush=True)
            if not ok:
                continue
            x = ref.generate_input(m, 'router', seed=3)['x']
            out = torch.empty((m, 256), device='cuda')
            keep += [x, out]
            named.append((nm, lambda fn=fn, x=x, out=out: fn(x, out)))
        if os.environ.get('CHECK_ONLY') or not named:
            continue
        rows, tf = time_fns(named, reps=int(os.environ.get('REPS', '41')), rounds=int(os.environ.get('ROUNDS', '5')))
        report(f'm={m} cold', sorted(rows, key=lambda r: r[1]), tf)
        if os.environ.get('TL'):
            for c in RQZ:
                if 8 * c[0] != bk:
                    continue
                G = 16 // c[4] * c[1] + 4
                tl = torch.zeros(G * 16, dtype=torch.int64, device='cuda')
                x = ref.generate_input(m, 'router', seed=3)['x']
                out = torch.empty((m, 256), device='cuda')
                f = rqz_fn(c, tl)
                v = timeline(lambda: f(x, out), tl, G, 16)
                vw = v[4:]
                print(f'   TL rqz{c} m={m}: loop {float(vw[:, 3].median()):.2f}/{float(vw[:, 3].max()):.2f} rdy {float(vw[:, 4].median()):.2f}/{float(vw[:, 4].max()):.2f} '
                      f'end {float(vw[:, 5].median()):.2f}/{float(vw[:, 5].max()):.2f} epoch seen {float(vw[:, 6].median()):.2f}/{float(vw[:, 6].max()):.2f} '
                      f'| zeroing published {float(v[:4, 6].max()):.2f}', flush=True)
