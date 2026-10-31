"""Does one 4-byte ld.global.cg per 32-B sector leave a 33.5 MB region in L2? Time an evict_first 16-B streaming read
of the region after [read flush] vs after [read flush + warm]."""
import os, sys, torch
sys.argv = [sys.argv[0], "--T", "128", "--reps", "3"]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "l2warm.py")).read().split("# control:")[0].split("for num, den in")[0])
Uh = U[:4096].contiguous()
def tread(pre_fn, label):
    gp = capture(pre_fn)
    gr = capture(lambda: mod.stream_ef(Uh, sink))
    ts = []
    for _ in range(15):
        gp.replay()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(s):
            e0.record(s); gr.replay(); e1.record(s)
        torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3)
    ts.sort(); print(f"{label:40s}: read 33.5 MB {ts[7]:6.1f} us (min {ts[0]:6.1f})", flush=True)
def fl(): flush.fill_(1); flush.sum()
def fl_rd(): flush.sum()
tread(fl, "fill+sum flush (cold)")
tread(lambda: (fl(), mod.warm(Uh, 1, 1, sink)), "fill+sum flush + warm (ld.cg per sector)")
tread(lambda: (fl(), mod.stream_ef(Uh, sink)), "fill+sum flush + full evict_first read")
tread(lambda: (fl(), torch.sum(Uh.view(torch.int32))), "fill+sum flush + torch.sum read")
tread(lambda: None, "no flush (back to back)")
