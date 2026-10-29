# agent_m256: exactness + local judge-style timing of rtzy (src/rtzy.cu = rtz + zeroing CTAs / staged first issue) vs rtz
# usage (container): python scratch/agent_m256/test_rtzy.py [m ...]; env RTZY="rw,kbc,stg,nh,ldr,cl,abl,opt;..." (else the
# default list), TL=1 timelines, REPS / ROUNDS, CHECK_ONLY=1. Takes the GPU lock itself (fcntl) after building.
import sys, fcntl
sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_m256')
from common_r import *

DEF = {128: [(1, 8, 8, 1, 3, 1, 0, 128), (1, 8, 8, 1, 3, 1, 0, 640), (1, 8, 8, 1, 3, 1, 0, 1152), (1, 8, 8, 1, 3, 1, 0, 1664)],
       256: [(2, 8, 7, 2, 3, 1, 0, 129), (2, 8, 7, 2, 3, 1, 0, 641), (2, 8, 7, 2, 3, 1, 0, 1153), (2, 8, 7, 2, 3, 1, 0, 1665)]}
CPP = "void rtzy_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl, int64_t RW, int64_t KBC, int64_t STG, int64_t NH, int64_t LDR, int64_t CL, int64_t ABL, int64_t OPT);"


def pack_rtz(hi, lo):
    """[8 m64 tiles][128 kb][64 rows][64 k]: tile row 16 w + 8 h + g = (h ? lo : hi) of expert 32 tile + 8 w + g."""
    H = hi.view(8, 4, 8, 128, 64)
    L = lo.view(8, 4, 8, 128, 64)
    P = torch.stack([H, L], dim=2)
    return P.permute(0, 4, 1, 2, 3, 5).contiguous().view(-1)


if __name__ == '__main__':
    ms = [int(a) for a in sys.argv[1:]] or [128, 256]
    cfgs = {m: DEF.get(m, DEF[256]) for m in ms}
    if os.environ.get('RTZY'):
        c = [tuple(int(v) for v in s.split(',')) for s in os.environ['RTZY'].split(';')]
        cfgs = {m: c for m in ms}
    allc = sorted({c for m in ms for c in cfgs[m]})
    src = '#define RTZY_LIST ' + ' '.join('RTZYL(' + ', '.join(str(v) for v in c[:7]) + f', {c[7] & ~64})' for c in dict.fromkeys(allc)) + '\n'
    src += open(ROOT + '/src/rtzy.cu').read()
    ext = build('m256_rtzy', src, CPP, ['rtzy_run'])
    _lk = open('/work/.gpu.lock', 'w'); fcntl.flock(_lk, fcntl.LOCK_EX)
    print('gpu lock acquired', time.strftime('%H:%M:%S'), flush=True)
    W, w, hi, lo = weights()
    wp = pack_rtz(hi, lo)
    SYNC = {}

    def sync(key):
        if key not in SYNC:
            SYNC[key] = (torch.zeros(4096, dtype=torch.int32, device='cuda'), torch.zeros(1024, dtype=torch.int32, device='cuda'))
        return SYNC[key]
    nol = torch.empty(0, dtype=torch.int64, device='cuda')

    def fn_of(c, tl=nol):
        def f(x, out):
            tk, rd = sync(c)
            ext.rtzy_run(wp, x, out, tk, rd, tl, *c)
        return f
    for m in ms:
        named, keep = [], []
        for c in cfgs[m]:
            fn = fn_of(c)
            if c[6]:
                ok, msg = True, 'ablation (not checked)'
            else:
                try:
                    ok, msg = check(fn, m)
                except Exception as e:
                    ok, msg = False, str(e)[:300]
            print(f'  m={m} rtzy{c}: {"OK" if ok else "FAIL"} {msg}', flush=True)
            if not ok:
                continue
            x = ref.generate_input(m, 'router', seed=3)['x']
            out = torch.empty((m, 256), device='cuda')
            keep += [x, out]
            named.append((f'rtzy{c}', lambda fn=fn, x=x, out=out: fn(x, out)))
        if os.environ.get('CHECK_ONLY') or not named:
            continue
        rows, tf = time_fns(named, reps=int(os.environ.get('REPS', '41')), rounds=int(os.environ.get('ROUNDS', '5')))
        report(f'm={m} cold', sorted(rows, key=lambda r: r[1]), tf)
        if os.environ.get('TL'):
            for c in cfgs[m]:
                TT = (m + 127) // 128
                G = TT * (8 // c[0]) * (128 // c[1]) + (4 if c[7] & 512 else 0)
                tl = torch.zeros(G * 16, dtype=torch.int64, device='cuda')
                x = ref.generate_input(m, 'router', seed=3)['x']
                out = torch.empty((m, 256), device='cuda')
                f = fn_of(c, tl)
                v = timeline(lambda: f(x, out), tl, G, 16)
                if c[7] & 512:
                    vz, v = v[:4], v[4:]
                names = ['start', 'issued', 'kb0', 'loop', 'rdy', 'end', 'epoch']
                line = f'   TL rtzy{c} m={m}: ' + '  '.join(f'{names[i]} {float(v[:, i].median()):.2f}/{float(v[:, i].max()):.2f}' for i in range(7))
                if c[7] & 512:
                    line += f' | zeroing CTAs publish {float(vz[:, 6].median()):.2f}/{float(vz[:, 6].max()):.2f}'
                print(line, flush=True)
                print('      per k-block data ready (median/max): ' + ' '.join(f'{float(v[:, 8 + j].median()):.2f}/{float(v[:, 8 + j].max()):.2f}' for j in range(8)), flush=True)
