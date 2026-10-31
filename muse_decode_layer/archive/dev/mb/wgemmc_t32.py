"""wgemmc (12-bit pooler + router GEMV) in isolation at T = 1 / 16 / 24 / 32: graph replay time (cold L2), error vs an
fp32 reference; env WCMS_AB=1 also runs the v297 mma.sync consumers (prew bit 20) for T > 8; arg 'ncu': one launch each.
usage: python dev/mb/wgemmc_t32.py layer.py [ncu]"""
import os, sys, importlib.util, statistics
import torch
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import reference as ref
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
NCU = len(sys.argv) > 2 and sys.argv[2] == "ncu"
dev = "cuda"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev)
ext = L._load()
router = w["router"].float(); hi = router.to(torch.bfloat16); lo = (router - hi.float()).to(torch.bfloat16)
prw = torch.cat([w["pooler"], hi, lo], 0).contiguous()
pr_c = L._ct_compress(prw)
N = prw.shape[0]
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
nozero = torch.zeros(0, device=dev, dtype=torch.float32)
nozi = torch.zeros(4, device=dev, dtype=torch.int32)
MSV = [0, 1]
for T in (1, 16, 24, 32):
    x = torch.randn((T, 8192), device=dev).to(torch.bfloat16)
    ref_ = x.float() @ prw.float().t()
    for ms in MSV:
        p = torch.zeros((T, 4096), device=dev, dtype=torch.float32)
        lg = torch.zeros((T, 512), device=dev, dtype=torch.float32)

        def run():
            p.zero_(); lg.zero_()
            ext.wgemmc(*pr_c, x, p, lg, N, 4096, 512, nozero, (ms << 21), nozi)
        run(); torch.cuda.synchronize()
        err = ((torch.cat([p, lg], 1) - ref_).norm() / ref_.norm()).item()
        if NCU:
            run(); torch.cuda.synchronize()
            print(f"T={T} ms={ms} err {err:.1e} (ncu launch done)", flush=True)
            continue
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
        ts = []
        for _ in range(80):
            flush.sum()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3)
        print(f"T={T} ms={ms}: wgemmc (+2 memsets) {statistics.median(ts):.2f} us, err {err:.1e}", flush=True)
