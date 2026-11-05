"""GPU-wide throughput over time from per-item completion stamps (MOE_TRACE + MOE_IT builds): every A item = one 36 KB
unit, W items = 16 units; binned by completion time. Shows where the kernel loses bandwidth (start, middle, end).
usage: python tools/aggbw.py sub.py flags shapes [bin_us]   e.g. tools/aggbw.py sub_v115.py -DALLT d1,d16n 2"""
import sys, importlib.util, torch, fcntl, re, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TRACE = True
sub.EXTRA_FLAGS = ['-DMOE_IT'] + [f for f in sys.argv[2].split(',') if f]
lab = open('/work/muse_moe_w4a16/tools/lab_template.py').read()
ns = {'torch': torch}
exec(re.search(r'(_DIAG_COUNTS = \{.*?\n\}\n)', lab, re.S).group(1), ns)
exec(re.search(r'(def _diag_inputs\(.*?"config": \{.*?\}\}\n)', lab, re.S).group(1), ns)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
shapes = sys.argv[3].split(',')
B = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
UNIT = 36864
for name in shapes:
    bs, counts = ns['_DIAG_COUNTS'][name]
    d = ns['_diag_inputs'](bs, counts, 'cuda')
    for _ in range(2): sub.kernel_fn(d, st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): sub.kernel_fn(d, st)
    curves = []
    for rep in range(5):
        flush.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        ev = a.elapsed_time(b) * 1e3
        tr = sub._module().get_trace().view(132, 128).cpu().long()
        t0 = int(tr[:, 0][tr[:, 0] > 0].min())
        ends = []
        tot = 0
        for cta in range(132):
            for k in range(100):
                v = int(tr[cta, 10 + k])
                if v < t0 or v - t0 > 5e6: break
                kind = v & 7
                u = 1 if kind <= 2 else 16
                ends.append((((v & ~7) - t0) / 1000.0, u))
                tot += u
        kend = (tr[:, 7][tr[:, 7] > 0].max().item() - t0) / 1000.0
        nb = int(kend / B) + 2
        bins = [0] * nb
        for t, u in ends:
            bins[min(int(t / B), nb - 1)] += u
        curves.append((ev, kend, tot, bins))
    ev = statistics.median(c[0] for c in curves); kend = statistics.median(c[1] for c in curves)
    tot = curves[0][2]
    nb = max(len(c[3]) for c in curves)
    med = [statistics.median((c[3][i] if i < len(c[3]) else 0) for c in curves) for i in range(nb)]
    floor = tot * UNIT / 4.45e6  # us at 4.45 TB/s (H200 rate; H100 ~3.0)
    print(f"{name}: ev {ev:.1f} kernel end {kend:.1f} us, {tot} units ({tot * UNIT / 1e6:.0f} MB): "
          f"floor@4.45 {floor:.1f} us, @3.0 {tot * UNIT / 3.0e6:.1f} us")
    print("  TB/s per %.0f-us bin: " % B + " ".join(f"{m * UNIT / (B * 1e6):.2f}" for m in med))
