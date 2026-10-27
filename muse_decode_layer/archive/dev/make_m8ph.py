"""H200 moe8 phase probe: out = src + a probe at the end of prepare() that compiles the layer's own moe8 source with
-DM8_TRACE and prints per-phase stamps (globaltimer per CTA, us after the first moe8 CTA entry; median / max over CTAs,
median over launches) for synthetic routings d1e2 / d1e3 / v1e7 (moe8 + moe8c graph replays, L2 flushed before each).
usage: python make_m8ph.py src.py out.py"""
import re, sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()

PROBE = r'''

def _m8ph_probe(st):
    import statistics, time
    t_w = time.time()
    dev = "cuda"
    m = load_inline("muse_m8ph_probe", cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC, functions=["moe8_run", "moe8c_run", "moe8_trace"],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DM8_TRACE", "-DM8_TRK=99"], verbose=False)
    print(f"M8PH compiled in {time.time() - t_w:.0f} s", flush=True)
    w2q = st["mw2q"]
    z = torch.zeros((256, 4096), dtype=torch.float32, device=dev)
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    ls_t = torch.tensor([0], dtype=torch.int32, device=dev)
    E0 = torch.empty(0, device=dev)
    E0i = torch.zeros(4, device=dev, dtype=torch.int32)
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(5)
    cases = {"d1e2": (1, [[3, 17]]), "d1e3": (1, [[3, 17, 25]]),
             "v1e7": (8, [[1, 4], [4], [7, 9], [1], [12, 20], [4, 30], [9], [20, 1]])}
    names = {0: "entry", 1: "after PDL wait", 2: "tables ready", 53: "cluster arrive done", 54: "P: after bar 6",
             55: "P: policies made", 51: "C: B loads issued", 52: "C: cluster wait done", 49: "P: first TMA issued",
             48: "C: first stage data", 59: "C: loop end", 60: "exit (cluster_sync)", 61: "moe8c entry", 62: "moe8c after wait",
             63: "moe8c end"}
    for k in range(14):
        names[3 + 2 * k] = f"W13({k}) end"
        names[4 + 2 * k] = f"W2({k}) start"
    for k in range(16):
        names[32 + k] = f"W2({k}) end"
    order = [0, 1, 2, 53, 51, 52, 54, 55, 49, 48] + sum([[3 + 2 * k, 4 + 2 * k, 32 + k] for k in range(12)], []) + [59, 60, 61, 62, 63]
    tr = torch.zeros(264 * 64, dtype=torch.int64)
    for case, (T, sets) in cases.items():
        ids = torch.empty((T, 8), dtype=torch.int32)
        for t in range(T):
            loc = list(sets[t])
            rest = torch.randperm(224, generator=torch.Generator().manual_seed(t)).tolist()[: 8 - len(loc)]
            ids[t] = torch.tensor(loc + [32 + v for v in rest], dtype=torch.int32)
        ids = ids.to(dev)
        x = torch.randn((T, 4096), generator=gen, device=dev).to(torch.bfloat16)
        wts = torch.rand((T, 8), generator=gen, device=dev) + 0.1
        out8 = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
        def run8():
            m.moe8_run(x, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G, E0, E0, E0, E0, wts, E0i)
            m.moe8c_run(z, ids, ls_t, wts, st["post_w32"], out8, E0, E0, st["mgs2"], E0)
        s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_):
            run8(); run8()
        torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run8()
        torch.cuda.synchronize()
        m.moe8_trace(tr)
        acc = {sl: ([], []) for sl in order}
        evs, spans = [], []
        for r in range(24):
            flush.sum(); torch.cuda.synchronize()
            a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a_.record(); g.replay(); b_.record(); torch.cuda.synchronize()
            evs.append(a_.elapsed_time(b_) * 1e3)
            m.moe8_trace(tr)
            v = tr.view(264, 64).double()
            e0 = v[:G, 0]
            t0 = e0[e0 > 0].min()
            for sl in order:
                col = v[:T, sl] if sl >= 61 else v[:G, sl]
                col = col[col > 0]
                if len(col) == 0:
                    continue
                d = (col - t0) / 1000.0
                acc[sl][0].append(d.median().item()); acc[sl][1].append(d.max().item())
            c63 = v[:T, 63]
            spans.append(((c63[c63 > 0].max() - t0) / 1000.0).item() if (c63 > 0).any() else float("nan"))
        print(f"M8PH {case}: event {statistics.median(evs):.2f} us, first moe8 entry -> last moe8c end {statistics.median(spans):.2f} us", flush=True)
        for sl in order:
            md, mx = acc[sl]
            if len(md) == 0:
                continue
            print(f"M8PH {case}   {names[sl]:22s} med {statistics.median(md):6.2f}  max {statistics.median(mx):6.2f}", flush=True)
        del g
    z.zero_()
    print(f"M8PH done ({time.time() - t_w:.0f} s)", flush=True)
'''
i = s.index("\n\ndef _unpermute_quads(")
s = s[:i] + PROBE + s[i:]
old = "    _lt_tune(st, dev)\n    return st\n"
assert s.count(old) == 1
s = s.replace(old, "    _lt_tune(st, dev)\n    try:\n        _m8ph_probe(st)\n    except Exception as _e:\n        import traceback\n        print('M8PH failed:', repr(_e), traceback.format_exc()[-2000:], flush=True)\n    return st\n")
s = re.sub(r'"muse_layer_(v\d+)(_attn|_moe|_m8|_uk)?"', lambda m: f'"muse_layer_{m.group(1)}ph{m.group(2) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
