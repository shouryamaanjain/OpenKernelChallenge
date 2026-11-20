import sys, torch
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
from run import load_module
sub = load_module("/work/muse_decode_layer/sub_v6.py", "sub")   # non-PDL launches
ext = sub._load()
flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
def graph_time(fn, reps=50, cold=True):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    ts = []
    for _ in range(reps):
        if cold: flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); ts.append((a, b))
    torch.cuda.synchronize()
    v = sorted(a.elapsed_time(b) * 1e3 for a, b in ts); return v[len(v) // 2]
z = torch.zeros(1, device="cuda")
fixed = graph_time(lambda: z.add_(1))
print(f"fixed (1 tiny kernel) {fixed:.2f} us")
two = graph_time(lambda: (z.add_(1), z.add_(1))) - fixed
print(f"second tiny kernel adds {two:.2f} us")
dev = "cuda"
for T in (1, 32):
    logits = torch.randn(T, 256, device=dev); bias = torch.randn(256, device=dev) * 0.05
    ids = torch.empty(T, 8, dtype=torch.int32, device=dev); wts = torch.empty(T, 8, device=dev)
    a = torch.randn(T, 8192, device=dev); s = torch.randn(T, 8192, device=dev)
    al = torch.rand(8192, device=dev); be = torch.rand(8192, device=dev); g = torch.rand(8192, device=dev)
    s1 = torch.empty(T, 8192, device=dev); h = torch.empty(T, 8192, device=dev, dtype=torch.bfloat16)
    t_r = graph_time(lambda: ext.routing(logits, bias, ids, wts)) - fixed
    t_b = graph_time(lambda: ext.boundary1(a, s, al, be, g, s1, h)) - fixed
    t_bw = graph_time(lambda: ext.boundary1(a, s, al, be, g, s1, h), cold=False) - fixed
    print(f"T={T}: routing {t_r:.2f} us | boundary1 cold {t_b:.2f} us warm {t_bw:.2f} us")
