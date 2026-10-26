"""moe8 compute ceiling: plain build vs M8_L2SRC (weights from a small L2-resident window). python moe8_l2.py layer.py"""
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
builds = [("plain", []), ("l2_4M", ["-DM8_L2SRC=0x400000"]), ("l2_1M", ["-DM8_L2SRC=0x100000"]), ("noload", ["-DM8_NOLOAD"])] + [(n, f) for n, f in (("l2_4M_" + x, ["-DM8_L2SRC=0x400000", "-D" + x]) for x in os.environ.get("M8_EXTRA", "").split()) if x]
mods = {}
for name, fl in builds:
    mods[name] = load_inline("muse_moe8l_" + name, cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC, functions=["moe8_run", "moe8c_run", "moe8_trace"],
                             extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + fl, verbose=False)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
w2q = w2_quads(st["mw2"])
z = torch.zeros((64, 4096), dtype=torch.float32, device=dev)
G = torch.cuda.get_device_properties(dev).multi_processor_count
ls_t = torch.tensor([0], dtype=torch.int32, device=dev)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
gen = torch.Generator(device=dev).manual_seed(5)
E0 = torch.empty(0, device=dev)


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
    E = len(set(sum(sets, [])))
    wts = torch.rand((T, 8), generator=gen, device=dev) + 0.1
    for mname, m in mods.items():
        fn = lambda: m.moe8_run(x, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G, E0, E0, E0, E0, wts)
        fn(); fn(); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        ts = []
        for i in range(25):
            flush.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1e3)
        t = statistics.median(ts)
        byt = E * (512 * 36864 + 64 * 256 * 576)
        print(f"{cname} {mname}: {t:.1f} us  ({byt / t / 1e3:.2f} TB/s, {byt / t / 1e3 / G * 1e3:.1f} GB/s/SM)", flush=True)
        z.zero_()
