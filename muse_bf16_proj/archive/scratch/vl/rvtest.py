# A/B: rv FMT 0 (VL) vs FMT 1 (12-bit d9, no escapes) on one shape; graph replays with a cold L2 (read flush).
import torch, math, sys, os, time, statistics as stt
sys.path.insert(0, os.path.dirname(__file__))
from torch.utils.cpp_extension import load
import vlenc
root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ext = load(name="rv_ext", sources=[f"{root}/src/rv.cu"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas=-v"],
           verbose=bool(os.environ.get("VERB")))

def d9_units(w, WK):
    N, K = w.shape; S, KB = N // 16, K // 64; KU = KB // WK
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hb, lb = u >> 8, u & 0xFF
    e7, sign = hb & 0x7F, hb >> 7
    cnt = torch.bincount(e7.flatten(), minlength=128).cpu()
    base = int(torch.stack([cnt[b:b + 8].sum() for b in range(121)]).argmax())
    e3 = (e7 - base).clamp(0, 7)
    code = (sign << 3) | e3
    lb5 = lb.view(S, 16, KB, 4, 16); c5 = code.view(S, 16, KB, 4, 16)
    p0 = lb5[:, 0:8].permute(0, 2, 1, 3, 4); p1 = lb5[:, 8:16].permute(0, 2, 1, 3, 4)
    p2 = (c5[:, 0:8] | (c5[:, 8:16] << 4)).permute(0, 2, 1, 3, 4)
    units = torch.stack([p0, p1, p2], dim=2).contiguous().to(torch.uint8).view(S, KB, 1536)
    v = units.view(-1, 1536)
    c = v[:, 1024:].contiguous().view(-1, 4).to(torch.int32)
    e0, s0, e8, s8 = c & 7, (c >> 3) & 1, (c >> 4) & 7, (c >> 7) & 1
    v[:, 1024:] = (e0 | (torch.roll(s8, shifts=1, dims=1) << 3) | (e8 << 4) | (s0 << 7)).to(torch.uint8).view(-1, 512)
    st = units.view(S, WK, KU, 1536).permute(2, 0, 1, 3).contiguous()
    base4 = base * 0x01010101
    return st, base4

def timeit(fn, flush, reps=60):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        fn(); torch.cuda.synchronize()
        with torch.cuda.graph(g): fn()
    torch.cuda.synchronize()
    ts = []
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for r in range(reps):
        flush()
        e0.record(); g.replay(); e1.record(); e1.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000)
    return stt.median(ts[5:])

def main():
    shape = os.environ.get("SHAPE", "pooler")
    N, K = {"pooler": (4096, 8192), "qkv": (2304, 8192), "unpooler": (8192, 4096), "o": (8192, 1024)}[shape]
    m = int(os.environ.get("M", "1"))
    torch.manual_seed(0)
    w = (torch.randn(N, K, device='cuda') / math.sqrt(K)).to(torch.bfloat16)
    x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
    ref = (x.double() @ w.double().T)
    flushbuf = torch.empty(512 << 20, dtype=torch.uint8, device='cuda')
    def flush(): flushbuf.view(torch.int64).sum()
    out = torch.empty(m, N, dtype=torch.bfloat16, device='cuda')
    MT = 1 if m <= 8 else 2
    cfgs = [tuple(int(v) for v in c.split(',')) for c in os.environ.get("CFGS", "16,1,1;16,2,1;16,1,2;16,2,2").split(';')]
    for WK, ST, SPC in cfgs:
        KU = K // 64 // WK
        enc = vlenc.encode(w, WK)
        d9, base4 = d9_units(w, WK)
        res = []
        for fmt in (0, 1):
            wt = enc['units'] if fmt == 0 else d9
            fn = lambda: ext.rv_run(fmt, MT, WK, KU, ST, SPC, wt, enc['eregion'], enc['lut'], x, out, enc['EB'] // 4, base4)
            fn(); torch.cuda.synchronize()
            err = float((out.double() - ref).norm() / ref.norm())
            t = timeit(fn, flush)
            res.append((t, err))
        mb_vl = (enc['units'].numel() + enc['eregion'].numel() * 4) / 1e6
        mb_d9 = d9.numel() / 1e6
        print(f"{shape} m={m} WK={WK} ST={ST} SPC={SPC}: VL {res[0][0]:.2f} us ({mb_vl:.1f} MB, err {res[0][1]:.1e}) | "
              f"d9 {res[1][0]:.2f} us ({mb_d9:.1f} MB, err {res[1][1]:.1e}) | diff {res[0][0] - res[1][0]:+.2f}", flush=True)

main()
