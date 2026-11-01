# eager variant: window set on the current stream, kernel launched directly after a flush
import sys, statistics, torch
sys.path.insert(0, '/work/muse_bf16_proj/scratch/l2emu')
import l2emu
E = l2emu.ext()
mp = E.max_persist(); print("set_limit", E.set_limit(mp), flush=True)
dev = 'cuda'
buf = torch.randn(50 << 18, device=dev)
out = torch.empty(1, device=dev)
FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
for hit in (0.0, 0.31, 0.6, 1.0, 0.0):
    E.clear_window()
    if hit > 0: E.set_window(buf.data_ptr(), buf.numel() * 4, hit)
    for _ in range(3): torch.sum(buf, dim=0, keepdim=True, out=out)
    ts = []
    for r in range(31):
        E.clear_window() if False else None
        FL.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); torch.sum(buf, dim=0, keepdim=True, out=out); b.record(); ts.append((a, b))
    torch.cuda.synchronize()
    print(f"hit {hit}: eager 50 MB sum {statistics.median(a.elapsed_time(b) * 1e3 for a, b in ts):.2f} us", flush=True)
E.clear_window()
