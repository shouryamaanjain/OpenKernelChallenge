# mqtest: build scratch/mq/mq_v0.cu, check against torch, time judge-style (CUDA graph replays after a 256 MB L2
# flush, minus the fixed cost of a 1-kernel graph), compare with cuBLAS. Usage: python mqtest.py [layer] [m] ...
import sys, os, statistics, torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, os.path.dirname(__file__))
from mqhost import compress_bf16, mq_records, mq_escapes, mq_records8

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, os.environ.get("MQ_SRC", "mq_v11.cu"))).read()
if os.environ.get("MQ_LIST_DEF"):
    SRC = "#define MQ_LIST(X) " + os.environ["MQ_LIST_DEF"] + "\n" + SRC
CPP = "void mq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t KB, int64_t base, int64_t MT, int64_t NRG, int64_t P, int64_t Q, int64_t NS, int64_t ILV, int64_t abl, int64_t S, torch::Tensor dbg, torch::Tensor esc, torch::Tensor nesc);"
import hashlib
mod = load_inline("mq_" + hashlib.md5(SRC.encode()).hexdigest()[:10], CPP, cuda_sources=SRC, functions=["mq_run"],
                  extra_cuda_cflags=["-O3", "-arch=sm_90a", "-lineinfo", "-DD9_LAYOUT"], extra_ldflags=["-lcuda"], verbose=False)

SHAPES = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096)}
FLUSH = torch.ones(64 << 20, dtype=torch.float32, device="cuda")


def flush():
    FLUSH.sum()


def graph_of(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def time_graphs(gs, reps=60):
    ev = [[] for _ in gs]
    for r in range(reps):
        order = range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))
        for i in order:
            flush()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record()
            ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]


def fixed_cost():
    x = torch.zeros(1, device="cuda")
    g = graph_of(lambda: x.add_(1))
    return time_graphs([g], 200)[0]


def pack(units, N, KB, NRG, Q, ILV):
    G, NSL = N // (NRG * 32), KB // Q
    u = units.view(G, NRG, 2, NSL, Q, 1536)
    u = u.permute(3, 0, 4, 1, 2, 5) if ILV else u.permute(0, 3, 4, 1, 2, 5)
    return u.contiguous().view(-1)


def main():
    layer = sys.argv[1] if len(sys.argv) > 1 else "unpooler"
    m = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    cfgs = [tuple(int(v) for v in c.split(",")) for c in sys.argv[3:]] or [(4, 2, 8, 4, 5, 1, 0)]
    N, K = SHAPES[layer]
    torch.manual_seed(0)
    W = (torch.randn(N, K, device="cuda") / K ** 0.5).to(torch.bfloat16)
    x = torch.randn(m, K, device="cuda").to(torch.bfloat16)
    c = compress_bf16(W.cpu())
    units, base, KB = c["units"], c["base"], K // 64
    ref = (x.double() @ W.double().T)
    out_lt = torch.empty(m, N, device="cuda", dtype=torch.bfloat16)
    gs, names = [graph_of(lambda: torch.mm(x, W.T, out=out_lt))], ["cublas"]
    outs, keep = [], []
    for cf in cfgs:
        MT, NRG, P, Q, NS, ILV, abl = cf[:7]
        S = cf[7] if len(cf) > 7 else 1
        wst = pack(units, N, KB, NRG, Q, ILV).cuda()
        out = torch.zeros(m, N, device="cuda", dtype=torch.bfloat16)
        G, C = N // (NRG * 32) * S, NRG * P
        dbg = torch.zeros(G * (C + 1) * 4 if abl & 64 else 0, dtype=torch.int64, device="cuda")
        if abl & 256:
            import re as _re
            _ver = int(_re.search(r"mq_v(\d+)", os.environ.get("MQ_SRC", "mq_v11.cu")).group(1))
            if _ver >= 8:
                el = mq_records8(N, K, base, c["rows"], c["cols"], c["hb"], NRG, P, S, Q)
                if el is None:
                    print("  ", cf, "too many escapes per warp"); continue
                el, en = el.cuda(), torch.zeros(0, dtype=torch.int32, device="cuda")
            else:
                el, en = mq_escapes(c, NRG, S, Q); el, en = el.cuda(), en.cuda()
        else:
            el = torch.zeros(0, dtype=torch.int32, device="cuda"); en = torch.zeros(0, dtype=torch.int32, device="cuda")
        rec = (el, en)
        fn = (lambda wst=wst, out=out, MT=MT, NRG=NRG, P=P, Q=Q, NS=NS, ILV=ILV, abl=abl, S=S, dbg=dbg, el=el, en=en:
              mod.mq_run(wst, x, out, KB, base, MT, NRG, P, Q, NS, ILV, abl, S, dbg, el, en))
        fn(); torch.cuda.synchronize()
        if abl & 64:
            flush(); fn(); torch.cuda.synchronize()
            d = dbg.view(G, C + 1, 4).double().cpu() / 1e3
            ts = d[:, 0, 3] * 1e3; t0 = ts.min()
            off = (ts - t0) / 1e3
            first = d[:, :C, 0].min(dim=1).values + off  # noqa
            loop = d[:, :C, 1].max(dim=1).values + off
            end = d[:, :C, 2].max(dim=1).values + off
            prod = d[:, C, 0] + off
            q = lambda v: "/".join(f"{v.quantile(z).item():.2f}" for z in (0.0, 0.5, 0.9, 1.0))
            print(f"  TL {cf}: start {q(off)} | first {q(first)} | producer done {q(prod)} | loop end {q(loop)} | end {q(end)}")
            if S > 1:
                lc = loop.view(-1, S); ec = end.view(-1, S)
                cl_last = lc.max(dim=1).values
                print(f"     cluster: loop-end skew {q(cl_last - lc.min(dim=1).values)} | end - cluster last loop end {q((ec - cl_last[:, None]).flatten())}"
                      f" | per-rank loop end med " + " ".join(f"{lc[:, r].median().item():.2f}" for r in range(S)))
        err = ((out.double() - ref).norm() / ref.norm()).item()
        ref32 = (x.float() @ W.float().T).to(torch.bfloat16)
        nbad = int(((out.float() - ref32.float()).abs() > 2 ** -6 * ref32.float().abs() + 1e-6).sum())
        print(f"  {cf}: elements off by > 1/64 rel vs fp32 ref: {nbad} / {out.numel()}")
        bad = (out.double() - ref).abs().max().item()
        outs.append((cf, err, bad))
        gs.append(graph_of(fn)); names.append(str(cf))
        keep.append((wst, out, dbg, rec, fn))   # graphs hold raw pointers: keep every captured tensor alive
    fx = fixed_cost()
    ts = time_graphs(gs, int(os.environ.get("MQ_REPS", "80")))
    print(f"{layer} m={m}  N={N} K={K}  escapes={len(c['rows'])}  fixed={fx:.2f} us")
    for nm, tt in zip(names, ts):
        extra = ""
        for cf, err, bad in outs:
            if str(cf) == nm: extra = f"  relL2 {err:.2e} maxabs {bad:.2e}"
        print(f"  {nm:24s} t = {tt - fx:6.2f} us{extra}")


if __name__ == "__main__":
    main()
