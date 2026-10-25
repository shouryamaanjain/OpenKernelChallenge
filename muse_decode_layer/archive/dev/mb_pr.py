import sys, torch
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
from run import load_module
ref = load_module("/work/muse_decode_layer/reference.py", "reference")
sub = load_module("/work/muse_decode_layer/sub_v6.py", "sub")   # non-PDL
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
st = sub.prepare(w)
ext = sub._load()
flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
def graph_time(fn, reps=30):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    ts = []
    for _ in range(reps):
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); ts.append((a, b))
    torch.cuda.synchronize()
    v = sorted(a.elapsed_time(b) * 1e3 for a, b in ts); return v[len(v) // 2]
z = torch.zeros(1, device="cuda"); fixed = graph_time(lambda: z.add_(1))
for T in (1, 8):
    h = torch.randn(T, 8192, device="cuda").to(torch.bfloat16)
    p = torch.zeros(T, 4096, device="cuda"); lg = torch.zeros(T, 256, device="cuda")
    t_pr = graph_time(lambda: ext.gemv(st["pr_p"], h, p, lg, 4096 + 512, 4096, 256)) - fixed
    t_p = graph_time(lambda: ext.gemv(st["pr_p"], h, p, p, 4096, 4096, 1)) - fixed
    q = torch.zeros(T, 2304, device="cuda")
    t_q = graph_time(lambda: ext.gemv(st["qkv_p"], h, q, q, 2304, 2304, 1)) - fixed
    print(f"T={T}: pooler+router {t_pr:.1f} us ({75.5/t_pr:.2f} TB/s) | pooler only {t_p:.1f} us ({67.1/t_p:.2f}) | qkv {t_q:.1f}")
