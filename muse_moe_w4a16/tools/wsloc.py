"""Per consumer warp means over A items (sub_v128ws -DMOE_TRACE -DMOE_WS): data wait, B load, stage_mma + slot
arrive, post (ns); warps 0-7 = SMSP w % 4 (producer warp 8 on SMSP 0, reducer 9 on 1, loader 10 on 2, helper 11 on 3).
usage: python tools/wsloc.py sub_v128ws.py [bs ...]"""
import sys, importlib.util, fcntl, statistics, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.EXTRA_FLAGS = ['-DMOE_TRACE', '-DMOE_WS'] + [a for a in sys.argv[2:] if a.startswith('-D')]
sub.TRACE = True
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
mod = sub._module()
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.empty(64 << 20, dtype=torch.float32, device='cuda')
for bs in [int(a) for a in sys.argv[2:] if not a.startswith('-D')] or [1, 16, 8]:
    acc = torch.zeros(8, 6, dtype=torch.float64)
    ends = []
    for seed in range(4):
        d = ref.generate_input(bs=bs, sharding='ep8', seed=777 + seed, device='cuda')
        for rep in range(2):
            flush.fill_(1.0); torch.cuda.synchronize()
            sub.kernel_fn(d, st); torch.cuda.synchronize()
        tr = mod.get_trace().view(132, 128).cpu().long()
        ends.append((tr[:, 7].max() - tr[:, 0].min()).item() / 1000)
        for wp in range(8):
            for j in range(4):
                acc[wp, j] += tr[:, 10 + 4 * wp + j].double().sum()
            acc[wp, 4] += tr[:, 60 + wp].double().sum()
            acc[wp, 5] += tr[:, 50 + wp].double().sum()
    print(f"bs {bs}: kernel {statistics.median(ends):.1f} us; per A item (ns): data wait / B / stage_mma+arrive / post (of which empty-buffer wait)", flush=True)
    for wp in range(8):
        n = max(acc[wp, 4].item(), 1)
        print(f'   w{wp} (SMSP {wp % 4}): items/CTA {n / 528:5.1f}  dw {acc[wp,0]/n:5.0f}  B {acc[wp,1]/n:5.0f}  mma {acc[wp,2]/n:5.0f}  post {acc[wp,3]/n:5.0f} (pempty {acc[wp,5]/n:4.0f})', flush=True)
