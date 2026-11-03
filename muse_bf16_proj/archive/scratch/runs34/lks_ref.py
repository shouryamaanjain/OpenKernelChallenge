# pure LDG stream reference at small grids on this GPU (probe_smcap's lk_run kind 2): per-CTA rate without TMA rings
import importlib.util, sys, fcntl, statistics, torch
spec = importlib.util.spec_from_file_location('m', 'scratch/runs34/probe_smcap.py'); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
ext = M._get_ext()
with open('/work/.gpu.lock', 'w') as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    fl = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
    ts_ = torch.zeros(2 * 2048, dtype=torch.int64, device='cuda'); sink = torch.zeros(1 << 16, dtype=torch.float32, device='cuda')
    buf = torch.empty(52 << 20, dtype=torch.uint8, device='cuda')
    z = torch.zeros(1, device='cuda'); gz = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gz): z.add_(1)
    for (mb, gr, bl) in [(12, 32, 1024), (12, 32, 512), (12, 32, 256), (25, 64, 1024), (50, 128, 1024)]:
        per = (mb << 20) // 16 // gr
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): ext.lk_run(2, gr, bl, 0, 0, ts_, buf, per, sink)
        tt, tz = [], []
        for r in range(101):
            for gg, acc in ((g, tt), (gz, tz)):
                fl.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gg.replay(); b.record(); torch.cuda.synchronize(); acc.append(a.elapsed_time(b) * 1e3)
        t = statistics.median(tt) - statistics.median(tz)
        byt = per * 16 * gr
        print(f"lks {mb} MB grid {gr} block {bl}: {t:.2f} us | per CTA {byt / gr / max(t - 1.3, 0.1) / 1e3:.1f} GB/s | total {byt / max(t - 1.3, 0.1) / 1e6:.2f} TB/s", flush=True)
