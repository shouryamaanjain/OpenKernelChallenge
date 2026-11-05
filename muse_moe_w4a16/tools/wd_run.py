"""W-stage breakdown of a *_wd build: python tools/wd_run.py sub.py case,case [flags...] [--flush]"""
import sys, json, importlib.util, torch, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
args = [a for a in sys.argv[3:] if a != '--flush']
flush_on = '--flush' in sys.argv
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.EXTRA_FLAGS = args
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
m = sub._module()
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for idx in [int(i) for i in sys.argv[2].split(',')]:
    d = ref.generate_input(**cases['benchmarks'][idx], device='cuda')
    for _ in range(3): sub.kernel_fn(d, st)
    torch.cuda.synchronize()
    m.clear_wd()
    if flush_on: flush.sum()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record(); sub.kernel_fn(d, st); ev1.record(); torch.cuda.synchronize()
    g = m.get_wd().view(132, 8, 8).cpu().double()
    stg = g[:, :, 4]; ok = stg > 0
    if not ok.any():
        print(f'case {idx}: no W units ({ev0.elapsed_time(ev1) * 1e3:.1f} us)'); continue
    per = [(g[:, :, i][ok] / stg[ok]).median().item() for i in range(4)]
    un = g[:, :, 5]
    unit = (g[:, :, 6][ok] / un[ok]).median().item(); post = (g[:, :, 7][ok] / un[ok]).median().item()
    byw = [((g[:, k, 1] / g[:, k, 4].clamp(min=1))[g[:, k, 4] > 0]).median().item() for k in range(8)]
    print(f'case {idx} ({ev0.elapsed_time(ev1) * 1e3:6.1f} us): per stage wait {per[0]:5.0f} comp {per[1]:5.0f} drain {per[2]:4.0f} '
          f'arrive {per[3]:4.0f} | per unit {unit:6.0f} (/32 = {unit / 32:5.0f}) post-sync {post:5.0f} | units/warp {un[ok].median().item():.0f} '
          f'| comp by warp ' + ' '.join(f'{v:.0f}' for v in byw), flush=True)
    if hasattr(m, 'get_wd2'):
        g2 = m.get_wd2().view(132, 8, 4).cpu().double()
        u2 = g2[:, :, 3]; ok2 = u2 > 0
        if ok2.any():
            pr = [(g2[:, :, i][ok2] / u2[ok2]).median().item() for i in range(3)]
            print(f'   run_w per unit: pre {pr[0]:6.0f} | stage loop {pr[1]:7.0f} (/32 = {pr[1] / 32:5.0f}) | epilogue {pr[2]:6.0f}', flush=True)
