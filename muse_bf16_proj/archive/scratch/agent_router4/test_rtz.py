# agent_router4: exactness + local judge-style timing of rtz next to the current router picks (rtc2 / rtw / rtws).
# usage (container, takes no lock itself: wrap in flock): python scratch/agent_router4/test_rtz.py [m ...]
#   env RTZ="rw,kq,kbc[,abl];..." configs; NOBASE=1 skips the baselines; TL=1 prints timelines; CHECK_ONLY=1
from common4 import *
import common4

RTZ = [(1, 8, 8, 2, 1, 1, 0, 1), (2, 8, 6, 2, 1, 1, 0, 1)]   # (RW, KBC, STG, NH, LDR, CL, ABL, OPT)
if os.environ.get('RTZ'):
    RTZ = [tuple(int(v) for v in c.split(',')) for c in os.environ['RTZ'].split(';')]
RTZ = [c + (2, 1, 1, 0, 1)[len(c) - 3:] if len(c) < 8 else c for c in RTZ]

CPP = """
void rtz_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl, int64_t RW, int64_t KBC, int64_t STG, int64_t NH, int64_t LDR, int64_t CL, int64_t ABL, int64_t OPT);
void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);
void rtw_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);
void rtws_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);
"""


def cuda_source():
    lst = '#define RTZ_LIST ' + ' '.join('RTZL(' + ', '.join(str(v) for v in c) + ')' for c in dict.fromkeys(c[:7] + (c[7] & ~64,) for c in RTZ)) + '\n'
    s = lst + open(HERE + '/rtz.cu').read()
    for f in ('rtc2.cu', 'rtw.cu', 'rtws.cu'):
        s += '\n#undef RTWL\n' + open(ROOT + '/src/' + f).read()
    return s


def pack_rtz(hi, lo):
    """[8 m64 tiles][128 kb][64 rows][64 k]: tile row 16 w + 8 h + g = (h ? lo : hi) of expert 32 tile + 8 w + g."""
    H = hi.view(8, 4, 8, 128, 64)
    L = lo.view(8, 4, 8, 128, 64)
    P = torch.stack([H, L], dim=2)   # (tile, w, hilo, g, kb, k)
    return P.permute(0, 4, 1, 2, 3, 5).contiguous().view(-1)


def pack_nc(hi, lo, nc):   # rtwp / rtws packed [256 / NC][128][2][NC][64]
    return torch.stack([hi.view(256 // nc, nc, 128, 64).permute(0, 2, 1, 3), lo.view(256 // nc, nc, 128, 64).permute(0, 2, 1, 3)],
                       dim=2).contiguous().view(-1, 64)


def pack64(hi, lo):        # rtc2 [4][128 kb][hi 64 | lo 64][64]
    return torch.stack([hi.view(4, 64, 128, 64).permute(0, 2, 1, 3), lo.view(4, 64, 128, 64).permute(0, 2, 1, 3)],
                       dim=2).contiguous().view(-1, 64)


if __name__ == '__main__':
    ext = build('ar4_rtz', cuda_source(), CPP, ['rtz_run', 'rtc2_run', 'rtw_run', 'rtws_run'],
                flags=['-Xptxas', '-v'] if os.environ.get('PTXV') else [])
    if os.environ.get('BUILD_ONLY'):
        sys.exit(0)
    ms = [int(a) for a in sys.argv[1:]] or [128, 256]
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
    empty_bf = torch.empty(0, dtype=BF, device='cuda')

    def rtz_fn(c, tl=nol):
        def f(x, out):
            tk, rd = sync(('rtz',) + c)
            ext.rtz_run(pk('rtz', lambda: pack_rtz(hi, lo)), x, out, tk, rd, tl, *c)
        return f

    def base_list(m):
        L = []
        if m <= 128:
            L += [('rtc2(64,8,8,64)', lambda x, out: ext.rtc2_run(pk('pk64', lambda: pack64(hi, lo)), x, out, 64, 8, 8, 64)),
                  ('rtws(128,16,8,6)', lambda x, out: ext.rtws_run(pk(('nc', 16), lambda: pack_nc(hi, lo, 16)), empty_bf, x, out, *sync('rtws16'), 128, 16, 8, 6))]
        else:
            L += [('rtw(128,32,8,6)', lambda x, out: ext.rtw_run(hi, lo, x, out, *sync('rtw32'), 128, 32, 8, 6)),
                  ('rtws(64,32,4,8)', lambda x, out: ext.rtws_run(pk(('nc', 32), lambda: pack_nc(hi, lo, 32)), empty_bf, x, out, *sync('rtws32'), 64, 32, 4, 8))]
        return L

    for m in ms:
        lst = (base_list(m) if not os.environ.get('NOBASE') else []) + [(f'rtz{c}', rtz_fn(c)) for c in RTZ]
        named, keep = [], []
        for nm, fn in lst:
            try:
                if nm.startswith('rtz') and eval(nm[3:])[6]:
                    x = ref.generate_input(m, 'router', seed=3)['x']; fn(x, torch.empty((m, 256), device='cuda')); torch.cuda.synchronize()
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
        cold = not os.environ.get('WARM')
        rows, tf = time_fns(named, reps=int(os.environ.get('REPS', '41')), rounds=int(os.environ.get('ROUNDS', '5')), cold=cold)
        report(f'm={m} {"cold" if cold else "WARM L2"}', sorted(rows, key=lambda r: r[1]), tf)
        if os.environ.get('TL'):
            for c in RTZ:
                TT = (m + 127) // 128
                G = TT * (8 // c[0]) * (128 // c[1])
                tl = torch.zeros(G * 16, dtype=torch.int64, device='cuda')
                x = ref.generate_input(m, 'router', seed=3)['x']
                out = torch.empty((m, 256), device='cuda')
                f = rtz_fn(c, tl)
                v = timeline(lambda: f(x, out), tl, G, 16, cold=not os.environ.get('WARM'))
                names = ['start', 'issued', 'kb0', 'loop', 'rdy', 'end', 'epoch']
                print(f'   TL rtz{c} m={m}: ' + '  '.join(f'{names[i]} {float(v[:, i].median()):.2f}/{float(v[:, i].max()):.2f}' for i in range(7)), flush=True)
                kbw = c[1]
                print(f'      per k-block (data ready, median/max): ' + ' '.join(f'{float(v[:, 8 + j].median()):.2f}/{float(v[:, 8 + j].max()):.2f}' for j in range(min(kbw, 8))), flush=True)
