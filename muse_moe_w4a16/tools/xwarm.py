"""Cold-L2 vs warm-L2 graph replays of a submission (same inputs every replay): with no flush, the previous replay's
code, routing, activations and small buffers stay in L2 (the weights, ~0.7 GB at bs 256, mostly do not), so the
difference bounds what cold instruction fetch + cold small data cost the kernel.

usage: python tools/xwarm.py sub.py [bs ...]   (takes /work/.gpu.lock)"""
import fcntl, importlib.util, statistics, sys, time
import torch

sys.path.insert(0, "/work/muse_moe_w4a16")
import reference as ref


def main():
    spec = importlib.util.spec_from_file_location("m", sys.argv[1])
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sizes = [int(a) for a in sys.argv[2:]] or [1, 8, 16, 32, 128, 256]
    w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
    st = m.prepare(w)
    flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    junk = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    with open("/work/.gpu.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        for bs in sizes:
            for seed in (20059, 31003, 31004):
                d = ref.generate_input(bs, "ep8", seed)
                for _ in range(2):
                    m.kernel_fn(d, st)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    m.kernel_fn(d, st)
                res = {}
                for mode in ("cold", "warm", "cold", "warm"):
                    ts = []
                    for _ in range(30):
                        if mode == "cold":
                            flush.sum()
                        else:
                            junk[:1024].sum()  # same launch pattern, no eviction
                        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        a.record(); g.replay(); b.record()
                        ts.append((a, b))
                    torch.cuda.synchronize()
                    res.setdefault(mode, []).extend(a.elapsed_time(b) * 1e3 for a, b in ts)
                c, wm = statistics.median(res["cold"]), statistics.median(res["warm"])
                print(f"bs {bs:3d} seed {seed}: cold {c:7.1f} us  warm {wm:7.1f} us  diff {c - wm:6.1f}", flush=True)
                del g


main()
