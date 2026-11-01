"""Per consumer warp means over A items for the a8 build (bs 1), MOE_WS; optional grid override (H200 emulation).
usage (container): python scratch/wsloc_a8.py sub_v180f.py [grid]"""
import sys, importlib.util, fcntl, statistics, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.EXTRA_FLAGS = sub.EXTRA_FLAGS + ['-DMOE_TRACE', '-DMOE_WS']
sub.TRACE = True
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
grid = int(sys.argv[2]) if len(sys.argv) > 2 else 0
if grid:
    st['own']['grid'] = grid
G = st['own']['grid']
mod = sub._module(1)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.empty(64 << 20, dtype=torch.float32, device='cuda')
for E in (2, 3):
    acc = torch.zeros(8, 6, dtype=torch.float64)
    ends = []
    cnt = 0
    for s in range(30000, 32000):
        d = ref.generate_input(1, 'ep8', seed=s, device='cuda')
        ids = d['topk_ids'].flatten()
        if int(((ids >= 0) & (ids < 32)).sum()) != E:
            continue
        for rep in range(2):
            flush.fill_(1.0); torch.cuda.synchronize()
            mod.get_trace().zero_()
            sub.kernel_fn(d, st); torch.cuda.synchronize()
        tr = mod.get_trace().view(132, 128).cpu().long()[:G]
        for wp in range(8):
            for j in range(4):
                acc[wp, j] += tr[:, 10 + 4 * wp + j].double().sum()
            acc[wp, 4] += tr[:, 60 + wp].double().sum()
            acc[wp, 5] += tr[:, 50 + wp].double().sum()
        cnt += 1
        if cnt == 4:
            break
    print(f"base a8 grid {G} E={E}: per A item (ns): data wait / B / stage_mma+arrive / post (pempty)", flush=True)
    for wp in range(4):
        n = max(acc[wp, 4].item(), 1)
        print(f'   w{wp}: items/CTA {n / (cnt * G):5.1f}  dw {acc[wp,0]/n:5.0f}  B {acc[wp,1]/n:5.0f}  mma {acc[wp,2]/n:5.0f}  post {acc[wp,3]/n:5.0f} (pempty {acc[wp,5]/n:4.0f})', flush=True)
