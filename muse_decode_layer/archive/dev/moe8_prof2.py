"""moe8 profiling: plain / no-red / traced builds on d1 E=2 and v1 E=7 routings. python moe8_prof.py layer.py"""
import os, sys, importlib.util, fcntl, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer/dev")
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline
from moe8_src import MOE8_SRC, MOE8_CPP, w2_quads

spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
dev = "cuda"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
mods = {}
for name, fl in (("plain", []), ("ns3", ["-DM8_NSLOT=3"]), ("trace", ["-DM8_TRACE"])):
    mods[name] = load_inline("muse_moe8_" + name, cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC, functions=["moe8_run", "moe8c_run", "moe8_trace"],
                             extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + fl, verbose=False)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
w2q = w2_quads(st["mw2"])
z = torch.zeros((64, 4096), dtype=torch.float32, device=dev)
cnt = torch.zeros((4,), dtype=torch.int32, device=dev)
G = torch.cuda.get_device_properties(dev).multi_processor_count
ls_t = torch.tensor([0], dtype=torch.int32, device=dev)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
gen = torch.Generator(device=dev).manual_seed(5)


def routing(T, local_sets):
    ids = torch.empty((T, 8), dtype=torch.int32)
    for t in range(T):
        loc = list(local_sets[t])
        rest = torch.randperm(224, generator=torch.Generator().manual_seed(t)).tolist()[: 8 - len(loc)]
        ids[t] = torch.tensor(loc + [32 + v for v in rest], dtype=torch.int32)
    return ids.to(dev)


cases = [("d1 E=2", 1, [[3, 17]]), ("d1 E=3", 1, [[3, 17, 25]]), ("v1 E=7", 8, [[1, 4], [4], [7, 9], [1], [12, 20], [4, 30], [9], [20, 1]])]
for cname, T, sets in cases:
    x = torch.randn((T, 4096), generator=gen, device=dev).to(torch.bfloat16)
    ids = routing(T, sets)
    wts = torch.rand((T, 8), generator=gen, device=dev) + 0.1
    out8 = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
    for mname, m in mods.items():
        fn = lambda: (m.moe8_run(x, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G), m.moe8c_run(z, ids, ls_t, wts, st["post_w32"], out8))
        fn(); fn(); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        ts = []
        for i in range(15):
            flush.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1e3)
        print(f"{cname} {mname}: {statistics.median(ts):.1f} us", flush=True)
        if mname == "trace":
            tr = torch.zeros(264 * 64, dtype=torch.int64)
            m.moe8_trace(tr)
            tr = tr.view(264, 64)[:G].double()
            t0 = tr[:, 0][tr[:, 0] > 0].min()
            names = {0: "start", 1: "wait", 59: "loop end", 60: "combine", 61: "end"}
            for slot in [0, 1] + list(range(3, 3 + 2 * 8)) + [59, 60, 61]:
                col = tr[:, slot]
                v = col[col > 0]
                if len(v) == 0:
                    continue
                v = (v - t0) / 1000.0
                nm = names.get(slot, (f"W13({(slot - 3) // 2}) done" if slot % 2 == 1 else f"xch({(slot - 4) // 2}) ok"))
                print(f"   {nm:14s} n={len(v):3d} min {v.min():7.2f} med {v.median():7.2f} max {v.max():7.2f}", flush=True)
