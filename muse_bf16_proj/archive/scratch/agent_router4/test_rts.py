# agent_router4: exactness + local judge-style timing of rts (small-m router) next to rtc2 small-token-tile configs.
# usage (container; wrap in flock): python scratch/agent_router4/test_rts.py [m ...]
#   env RTS="T,KBC[,ABL,OPT];..." configs; TL=1 timelines; NOBASE=1; CHECK_ONLY=1
from common4 import *
import common4
sys.path.insert(0, HERE)
from test_rtz import pack_rtz, pack64

RTS = [(16, 8, 0, 128), (32, 8, 0, 128), (16, 8, 0, 0), (32, 8, 0, 0)]
if os.environ.get('RTS'):
    RTS = [tuple(int(v) for v in c.split(',')) for c in os.environ['RTS'].split(';')]
RTS = [c + (0, 128)[len(c) - 2:] if len(c) < 4 else c for c in RTS]

CPP = """
void rts_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl, int64_t T, int64_t KBC, int64_t ABL, int64_t OPT);
void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);
"""


def cuda_source():
    lst = '#define RTS_LIST ' + ' '.join('RTSL(' + ', '.join(str(v) for v in c) + ')' for c in dict.fromkeys(RTS)) + '\n'
    return lst + open(HERE + '/rts.cu').read() + '\n' + open(ROOT + '/src/rtc2.cu').read()


if __name__ == '__main__':
    ext = build('ar4_rts', cuda_source(), CPP, ['rts_run', 'rtc2_run'])
    ms = [int(a) for a in sys.argv[1:]] or [16, 32]
    W, w, hi, lo = weights()
    wpz = pack_rtz(hi, lo)
    wp64 = pack64(hi, lo)
    SYNC = {}

    def sync(key):
        if key not in SYNC:
            SYNC[key] = (torch.zeros(4096, dtype=torch.int32, device='cuda'), torch.zeros(1024, dtype=torch.int32, device='cuda'))
        return SYNC[key]

    nol = torch.empty(0, dtype=torch.int64, device='cuda')

    def rts_fn(c, tl=nol):
        return lambda x, out: ext.rts_run(wpz, x, out, *sync(('rts',) + c), tl, *c)

    for m in ms:
        lst = []
        if not os.environ.get('NOBASE'):
            nt = 16 if m <= 16 else 32
            lst += [(f'rtc2({nt},16,4,64)', lambda x, out, nt=nt: ext.rtc2_run(wp64, x, out, nt, 16, 4, 64)),
                    (f'rtc2({nt},16,8,64)', lambda x, out, nt=nt: ext.rtc2_run(wp64, x, out, nt, 16, 8, 64))]
        lst += [(f'rts{c}', rts_fn(c)) for c in RTS if c[0] >= m]
        named, keep = [], []
        for nm, fn in lst:
            try:
                if nm.startswith('rts') and eval(nm[3:])[2]:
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
        cold = not os.environ.get('WARM')
        rows, tf = time_fns(named, reps=int(os.environ.get('REPS', '41')), rounds=int(os.environ.get('ROUNDS', '5')), cold=cold)
        report(f'm={m} {"cold" if cold else "WARM L2"}', sorted(rows, key=lambda r: r[1]), tf)
        if os.environ.get('TL'):
            for c in RTS:
                if c[0] < m:
                    continue
                G = 8 * (128 // c[1]) + 4
                tl = torch.zeros(G * 16, dtype=torch.int64, device='cuda')
                x = ref.generate_input(m, 'router', seed=3)['x']
                out = torch.empty((m, 256), device='cuda')
                f = rts_fn(c, tl)
                v = timeline(lambda: f(x, out), tl, G, 16, cold=cold)
                vw = v[4:]
                names = ['start', 'issued', 'kb0', 'loop', 'rdy', 'end', 'epoch']
                print(f'   TL rts{c} m={m}: ' + '  '.join(f'{names[i]} {float(vw[:, i].median()):.2f}/{float(vw[:, i].max()):.2f}' for i in range(7))
                      + f'  | zeroing CTAs published {float(v[:4, 6].max()):.2f}', flush=True)
                print('      per k-block (median): ' + ' '.join(f'{float(vw[:, 8 + j].median()):.2f}' for j in range(8)), flush=True)
