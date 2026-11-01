# sanity: a 50 MB read-only stream (graph replay after a 256 MB flush) with the window's hitRatio 0 / 0.31 / 0.5
import sys, statistics, torch
sys.path.insert(0, '/work/muse_bf16_proj/scratch/l2emu')
import l2emu
E = l2emu.ext()
mp = E.max_persist(); print("max window", E.max_window(), "max persist", mp, "set_limit", E.set_limit(mp), flush=True)
dev = 'cuda'
buf = torch.randn(50 << 18, device=dev)            # 50 MB fp32
out = torch.empty(1, device=dev)
FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
z = torch.zeros(1, device=dev)
gfix = graph(lambda: z.add_(1))
for hit in (0.0, 0.31, 0.5, 0.0):
    E.clear_window()
    if hit > 0: print("set_window", E.set_window(buf.data_ptr(), buf.numel() * 4, hit), flush=True)
    g = graph(lambda: torch.sum(buf, dim=0, keepdim=True, out=out))
    ts, tf = [], []
    for r in range(41):
        FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record()
        FL.sum(); c, d = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        c.record(); gfix.replay(); d.record()
        ts.append((a, b)); tf.append((c, d))
    torch.cuda.synchronize()
    t = statistics.median(a.elapsed_time(b) * 1e3 for a, b in ts) - statistics.median(c.elapsed_time(d) * 1e3 for c, d in tf)
    print(f"hit {hit}: 50 MB stream {t:.2f} us", flush=True)
E.clear_window()
