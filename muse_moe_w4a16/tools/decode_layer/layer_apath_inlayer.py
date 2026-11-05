"""In-layer vs standalone A-path MoE time (decode layer sub_final62c): CUPTI kernel timestamps of a graph replay of
kernel_fn (A-path end - previous kernel end, and its own duration) vs the same moe_forward call replayed alone (graph,
same captured args). usage: python scratch/layer_apath_inlayer.py"""
import os, sys, json, importlib.util, fcntl, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
from torch.profiler import profile, ProfilerActivity
import run as H
import dev.run_judge  # noqa: F401
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", "/work/muse_decode_layer/sub_final62c.py")
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
orig = L._moe_mod
cap = {}


class Grab:
    def __init__(self, m):
        self.m = m

    def moe_forward(self, *args):
        cap["args"] = args; cap["mod"] = self.m
        return self.m.moe_forward(*args)


def wrapped(b=0, v=None, x=None):
    m = orig(b, v, x)
    return Grab(m) if b in (8, 16) else m


def kernels(prof):
    ev = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    out = []
    for e in ev:
        out.append((e.time_range.start, e.time_range.end, e.name))
    out.sort()
    return out


for want in (("verify 1", "sliding"), ("decode 16", "sliding")):
    c = [c for c in cases if (c["load"], c["layer"]) == want][0]
    cc = {kk: v for kk, v in c.items() if kk not in ("load", "weight", "repeats")}
    data = H.gen(ref, {**cc, "seed": c["seed"]}, w, c["seed"])
    L._moe_mod = wrapped
    L.kernel_fn(data, st); torch.cuda.synchronize()
    L._moe_mod = orig
    g, _ = H.capture(lambda d: L.kernel_fn(d, st), data)
    args, mod = cap["args"], cap["mod"]
    ga = torch.cuda.CUDAGraph()
    mod.moe_forward(*args); torch.cuda.synchronize()
    with torch.cuda.graph(ga):
        mod.moe_forward(*args)
    inl, inl_dur, sa = [], [], []
    for r in range(12):
        flush.zero_(); torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            g.replay(); torch.cuda.synchronize()
        ks = kernels(prof)
        idx = [i for i, k in enumerate(ks) if "moe_kernel" in k[2]]
        if idx:
            i = idx[0]
            prev_end = max(k[1] for k in ks[:i]) if i > 0 else ks[i][0]
            inl.append(ks[i][1] - prev_end); inl_dur.append(ks[i][1] - ks[i][0])
        flush.zero_(); torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            ga.replay(); torch.cuda.synchronize()
        ks = kernels(prof)
        sa += [k[1] - k[0] for k in ks if "moe_kernel" in k[2]]
    print("%s %s: in-layer A path (end - prev end) med %.2f us, own duration med %.2f | standalone duration med %.2f us"
          % (want[0], want[1], statistics.median(inl), statistics.median(inl_dur), statistics.median(sa)), flush=True)
    names = [k[2][:40] for k in kernels(prof)]
