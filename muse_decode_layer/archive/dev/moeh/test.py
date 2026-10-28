"""moeh standalone: correctness vs an fp32 torch reference (and the layer's sibling MoE), and judge-style timing
(CUDA graph replays, 256 MB flush before each) of moeh vs the sibling on layer-like routings.
usage: python test.py LAYER.py [check|bench|both] [cases]   cases: d16,d32,v16,v32 (default all)
env: REPS (bench replays, default 30), MH_FLAGS (extra nvcc flags for moeh), TAG (module name suffix)"""
import os, sys, importlib.util, fcntl, statistics, math
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn.functional as F
import reference as ref
from nvfp4 import dequantize
from torch.utils.cpp_extension import load_inline
import importlib
moeh_src = importlib.import_module(os.environ.get("MH_SRC", "moeh_src"))

LAY = sys.argv[1]
MODE = sys.argv[2] if len(sys.argv) > 2 else "both"
CASES = (sys.argv[3] if len(sys.argv) > 3 else "d16,d32,v16,v32").split(",")
dev = "cuda"
spec = importlib.util.spec_from_file_location("lay", LAY)
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
flags = os.environ.get("MH_FLAGS", "").split()
mh = load_inline("moeh_dev_" + os.environ.get("TAG", "a"), cpp_sources=moeh_src.MOEH_CPP, cuda_sources=moeh_src.MOEH_SRC,
                 functions=["moeh_forward"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"] + flags,
                 verbose=False)
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)

# ---- MoE state as in the layer's prepare()
I = 4096
ar8 = torch.arange(8, device=dev); mt1 = torch.arange(512, device=dev).view(512, 1)
rows13 = torch.cat([8 * mt1 + ar8, I + 8 * mt1 + ar8], dim=1)
rows2 = 16 * torch.arange(256, device=dev).view(256, 1) + torch.arange(16, device=dev)
mw1 = torch.empty((32, 512, 32, 1152), dtype=torch.uint8, device=dev)
mw2 = torch.empty((32, 256, 32, 1152), dtype=torch.uint8, device=dev)
for e in range(32):
    mw1[e] = L._sib_repack(w["w13"][e], w["w13_sf"][e], rows13)
    mw2[e] = L._sib_repack(w["w2"][e], w["w2_sf"][e], rows2)
mgs1 = (w["w13_gs"][:32].float() * 128.0).contiguous()
mgs2 = (w["w2_gs"][:32].float() * 128.0).contiguous()
postw = (1.0 + w["post_expert_norm"].float()).contiguous()
SM = L.SIB_MAX_M
sib = dict(minter=torch.full((2 * (SM * 8 + 1), 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16),
           mzbuf=torch.full((2 * (SM * 8 + 1), 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16),
           mprevr=torch.full((2 * 8192,), 32, dtype=torch.uint8, device=dev),
           mctrl=torch.zeros((1024,), dtype=torch.int32, device=dev),
           mss=torch.zeros((SM * 8,), dtype=torch.float32, device=dev),
           mxp=torch.zeros(((SM * 8 + 64 * 160) * 8192,), dtype=torch.uint8, device=dev),
           mip=torch.zeros(((SM * 8 + 64 * 160) * 8192,), dtype=torch.uint8, device=dev))
NOZ = torch.empty(0, device=dev, dtype=torch.float32)
G = torch.cuda.get_device_properties(dev).multi_processor_count
# ---- moeh state
xp = torch.zeros((32 * 32 * 65536,), dtype=torch.uint8, device=dev)
ip = torch.zeros((32 * 32 * 65536,), dtype=torch.uint8, device=dev)
ybuf = torch.zeros((256 * 8, 4096), dtype=torch.bfloat16, device=dev)
ctrl = torch.zeros((256,), dtype=torch.int32, device=dev)

COUNTS = {"d16": (16, [12, 4, 4, 3, 2, 2, 1]), "d32": (32, [23, 7, 5, 4, 4, 3, 2, 1, 1, 1]),
          "v16": (128, [58, 34, 21, 15, 15, 13, 9, 4, 4, 3, 2, 2, 2, 1, 1, 1, 1]),
          "v32": (256, [106, 57, 35, 26, 24, 23, 20, 15, 10, 8, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 1]),
          "x32": (256, [180, 57, 35, 26, 24, 23, 20, 15, 10, 8]),   # a 2-pass expert
          "t16": (16, [1, 1, 1])}


def make_routing(case, seed=11, ls=0):
    T, counts = COUNTS[case]
    g = torch.Generator().manual_seed(seed)
    loc = [[] for _ in range(T)]
    perm_e = torch.randperm(32, generator=g).tolist()
    for j, c in enumerate(counts):
        e = perm_e[j]
        # tokens with room (< 8 local experts), random
        cand = [t for t in torch.randperm(T, generator=g).tolist() if len(loc[t]) < 8]
        assert len(cand) >= c, (case, j)
        for t in cand[:c]:
            loc[t].append(e)
    ids = torch.empty((T, 8), dtype=torch.int32)
    for t in range(T):
        rest = [32 + v for v in torch.randperm(224, generator=g).tolist()[: 8 - len(loc[t])]]
        row = [(ls + e) % 256 for e in loc[t]] + [(ls + r) % 256 for r in rest]
        perm = torch.randperm(8, generator=g).tolist()
        ids[t] = torch.tensor([row[i] for i in perm], dtype=torch.int32)
    wts = torch.rand((T, 8), generator=g) + 0.05
    wts = wts / wts.sum(1, keepdim=True)
    x = (torch.randn((T, 4096), generator=g) * 1.0).to(torch.bfloat16)
    return x.to(dev), ids.to(dev), wts.to(dev).float(), torch.tensor([ls], dtype=torch.int32, device=dev)


def ref_moe(x, ids, wts, ls):
    out = torch.zeros((x.shape[0], 4096), dtype=torch.float32, device=dev)
    local = (ids.long() - int(ls[0])) % 256
    xf = x.float()
    for e in torch.unique(local).tolist():
        if not 0 <= e < 32:
            continue
        tok, slot = (local == e).nonzero(as_tuple=True)
        W13 = dequantize(w["w13"][e], w["w13_sf"][e], w["w13_gs"][e])
        h = xf[tok] @ W13.T
        del W13
        inter = F.silu(h[:, :4096]) * h[:, 4096:]
        W2 = dequantize(w["w2"][e], w["w2_sf"][e], w["w2_gs"][e])
        y = inter @ W2.T
        del W2
        out.index_add_(0, tok, ref.post_expert_norm(y, w["post_expert_norm"]) * wts[tok, slot, None])
    return out


if "-DMH_CONT" in flags:   # contiguous stages: [expert][row block][granule][8 m-tiles][1152 B]
    hw1 = mw1.view(32, 64, 8, 32, 1152).permute(0, 1, 3, 2, 4).contiguous()
    hw2 = mw2.view(32, 32, 8, 32, 1152).permute(0, 1, 3, 2, 4).contiguous()
else:
    hw1, hw2 = mw1, mw2


def run_moeh(x, ids, wts, ls, out):
    mh.moeh_forward(x, ids, wts, ls, hw1, hw2, mgs1, mgs2, postw, xp, ip, ybuf, out, ctrl, G)


def run_sib(x, ids, wts, ls, out):
    T = x.shape[0]
    rr = L._MOERR | ((1 << 17) if T <= L._MOED3 else 0) | (L._MOEDQ1 << 18) | (L._MOEDQ1PC << 20)
    L._moe_mod().moe_forward(x, ids, wts, ls, mw1, mw2, mgs1, mgs2, postw, sib["minter"], sib["mzbuf"], out, sib["mctrl"],
                             sib["mxp"], sib["mip"], sib["mprevr"], G, rr, NOZ, NOZ, 0, sib["mss"], NOZ, 0, 1, 0, 0, 0, 0, NOZ)


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


lk = open("/work/.gpu.lock" if not os.environ.get("NOLOCK") else "/tmp/mh_nolock", "w")
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
for case in CASES:
    x, ids, wts, ls = make_routing(case)
    T = x.shape[0]
    if MODE in ("check", "both"):
        fcntl.flock(lk, fcntl.LOCK_EX)
        want = ref_moe(x, ids, wts, ls)
        o1 = torch.zeros((T, 4096), dtype=torch.bfloat16, device=dev)
        run_moeh(x, ids, wts, ls, o1)
        torch.cuda.synchronize()
        o1b = torch.zeros_like(o1)
        run_moeh(x, ids, wts, ls, o1b)   # second call: counters reset, slabs reused
        torch.cuda.synchronize()
        o2 = torch.zeros((T, 4096), dtype=torch.bfloat16, device=dev)
        run_sib(x, ids, wts, ls, o2)
        torch.cuda.synchronize()
        fcntl.flock(lk, fcntl.LOCK_UN)
        print(f"{case}: moeh rel err {rel(o1, want):.3e} (2nd call {rel(o1b, want):.3e}, bitwise same {bool(torch.equal(o1, o1b))}) "
              f"| sibling {rel(o2, want):.3e} | moeh vs sibling {rel(o1, o2):.3e} | ctrl after {int(ctrl.abs().sum())}", flush=True)
    if MODE in ("bench", "both"):
        res = {}
        KS = [k for k in (("moeh", run_moeh), ("sib", run_sib)) if k[0] in os.environ.get("BENCH", "moeh,sib").split(",")]
        for name, fn in KS:
            o = torch.zeros((T, 4096), dtype=torch.bfloat16, device=dev)
            s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_):
                fn(x, ids, wts, ls, o); fn(x, ids, wts, ls, o)
            torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn(x, ids, wts, ls, o)
            torch.cuda.synchronize()
            res[name] = []
        fcntl.flock(lk, fcntl.LOCK_EX)
        graphs = {}
        for name, fn in KS:
            o = torch.zeros((T, 4096), dtype=torch.bfloat16, device=dev)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn(x, ids, wts, ls, o)
            graphs[name] = g
        torch.cuda.synchronize()
        for r in range(int(os.environ.get("REPS", "30"))):
            for name, g in graphs.items():
                flush.sum(); torch.cuda.synchronize()
                a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a_.record(); g.replay(); b_.record(); torch.cuda.synchronize()
                res[name].append(a_.elapsed_time(b_) * 1e3)
        fcntl.flock(lk, fcntl.LOCK_UN)
        m = {k: statistics.median(v) for k, v in res.items()}
        nbytes = len(COUNTS[case][1]) * 28.3e6
        print(f"{case}: " + "  ".join(f"{k} {v:.1f} us" for k, v in m.items())
              + (f"  ({m['sib'] / m['moeh']:.3f}x)" if len(m) == 2 else "") + f"  floor@3.2TB/s {nbytes / 3.2e6:.1f} us", flush=True)
