import torch, statistics, fcntl
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): out = fn()
    return g
def tm(gs, reps=60):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
z = torch.zeros(1, device='cuda')
x = torch.zeros(32 * 256, device='cuda')
def k1(): z.add_(1)
def k2(): o = torch.zeros(32, 256, device='cuda'); z.add_(1); return o
def k3(): o = torch.empty(32, 256, device='cuda'); o.zero_(); z.add_(1); return o
def k4(): z.add_(1); z.add_(1)
ts = tm([graph(k1), graph(k2), graph(k3), graph(k4)])
print(f"1 kernel {ts[0]:.2f} | zeros+kernel {ts[1]:.2f} | empty+zero_+kernel {ts[2]:.2f} | 2 kernels {ts[3]:.2f}")
