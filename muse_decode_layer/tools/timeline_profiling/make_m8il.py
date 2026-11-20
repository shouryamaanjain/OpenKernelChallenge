"""H200 moe8 IN-LAYER phase probe: out = src + a probe at the end of prepare() that compiles the layer's own moe8 source
with -DM8_TRACE, swaps it into the layer (_moe8_mod) and replays the whole layer graph on judge-style inputs (the
judge's residual-stream basis, local_start = the busiest range) at v1 sliding / v1 full / d1 sliding, printing moe8's
per-phase stamps (globaltimer per CTA, us after the first moe8 CTA entry; median / max over CTAs, median over 24 cold-L2
replays), moe8's entry and moe8c's end relative to a stamp kernel at the start of the replay, and the local routing.
The same node then runs moe8 standalone on synthetic routings (d1e2, v1e7) for comparison.
Question: does moe8 run slower in the layer than standalone at T = 8 (judge profile ~60 us vs ~49 standalone)?
usage: python make_m8il.py src.py out.py"""
import re, sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()

PROBE = r'''

_M8IL_STAMP_SRC = """
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void m8il_stamp_k(unsigned long long* p) {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); p[0] = t;
}
void gstamp(torch::Tensor t) {
  m8il_stamp_k<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>((unsigned long long*)t.data_ptr());
}
"""


def _m8il_probe(st):
    import statistics, time, math
    t_w = time.time()
    dev = "cuda"
    m = load_inline("muse_m8il_probe", cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC,
                    functions=["moe8_run", "moe8c_run", "moe8_trace", "moe8c_slices"],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DM8_TRACE", "-DM8_TRK=99"], verbose=False)
    sk = load_inline("muse_m8il_stamp", cpp_sources="void gstamp(torch::Tensor t);", cuda_sources=_M8IL_STAMP_SRC,
                     functions=["gstamp"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    print(f"M8IL compiled in {time.time() - t_w:.0f} s", flush=True)
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    tr = torch.zeros(264 * 64, dtype=torch.int64)
    tst = torch.zeros(4, dtype=torch.int64, device=dev)
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    names = {0: "entry", 1: "after PDL wait", 2: "tables ready", 51: "C: B loads issued", 49: "P: first TMA issued",
             48: "C: first stage data", 59: "C: loop end", 60: "exit (cluster_sync)", 61: "moe8c entry", 62: "moe8c after wait",
             63: "moe8c end"}
    for k in range(14):
        names[3 + 2 * k] = f"W13({k}) end"
    order = [0, 1, 2, 51, 49, 48] + [3 + 2 * k for k in range(14)] + [59, 60, 61, 62, 63]

    def report(tag, replay, T, nrep=24, t_layer=False):
        acc = {sl: ([], []) for sl in order}
        ent, endc, evs = [], [], []
        for r in range(nrep):
            flush.sum(); torch.cuda.synchronize()
            a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a_.record(); replay(); b_.record(); torch.cuda.synchronize()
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
            if t_layer:
                tl0 = float(tst[0].item())
                ent.append((t0.item() - tl0) / 1000.0)
                c63 = v[:T, 63]
                if (c63 > 0).any():
                    endc.append((c63[c63 > 0].max().item() - tl0) / 1000.0)
        line = f"M8IL {tag}: event {statistics.median(evs):.2f} us"
        if t_layer:
            line += f", moe8 first entry {statistics.median(ent):.2f} us after the layer start"
            if endc:
                line += f", moe8c end {statistics.median(endc):.2f}"
        print(line, flush=True)
        for sl in order:
            md, mx = acc[sl]
            if len(md) == 0:
                continue
            print(f"M8IL {tag}   {names[sl]:22s} med {statistics.median(md):6.2f}  max {statistics.median(mx):6.2f}", flush=True)

    # ---- in-layer (judge-style inputs as the A/B probe builds them)
    gen = torch.Generator(device=dev).manual_seed(4321)
    _gb = torch.Generator().manual_seed(5354)
    mean = torch.randn((8192,), generator=_gb).to(dev)
    shared = torch.randn((4, 8192), generator=_gb).to(dev)
    g_ = globals()
    old_mod = g_["_moe8_mod"]
    old_maxt = g_["_MOE8_MAXT"]
    old_dyn = g_["_M8DYN"]
    g_["_moe8_mod"] = lambda: m
    try:
        for tag, Bt, L, layer, maxt in (("v1 sliding", 1, 8, "sliding", 8), ("v1 full", 1, 8, "full", 8),
                                         ("d1 sliding", 1, 1, "sliding", 8), ("d16 sliding moe8", 16, 1, "sliding", 32),
                                         ("d32 sliding moe8", 32, 1, "sliding", 32)):
            g_["_MOE8_MAXT"] = maxt
            g_["_M8DYN"] = 25 if maxt > 8 else old_dyn   # moe8 at T = 16 / 32 runs best with the dynamic tail (ab29)
            T, ctx = Bt * L, 80000
            window = 2048 if layer == "sliding" else 0
            if Bt > 1:
                u = torch.rand((Bt,), generator=gen, device=dev)
                seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, math.ceil(ctx * 1.075))
                longest = math.ceil(ctx * 1.075)
            else:
                seq = torch.full((Bt,), ctx, dtype=torch.int64, device=dev)
                longest = ctx
            max_pages = longest + L
            total = Bt * max_pages
            perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
            page_table = torch.full((Bt, max_pages), -1, dtype=torch.int32, device=dev)
            pp_ = (seq + L).tolist()
            o_ = 0
            for b_ in range(Bt):
                page_table[b_, :pp_[b_]] = perm[o_:o_ + pp_[b_]]
                o_ += pp_[b_]
            positions = (seq[:, None] + torch.arange(L, device=dev)).reshape(-1)
            cache_loc = torch.gather(page_table.long(), 1, positions.view(Bt, L)).reshape(-1)
            uu = torch.randn((2, 64), generator=gen, device=dev)
            uu = uu * torch.rsqrt(uu.pow(2).mean(-1, keepdim=True))
            lo, hi = (0.3, 0.75) if layer == "sliding" else (0.5, 0.62)
            c2 = lo + (hi - lo) * torch.rand((2, 1), generator=gen, device=dev)
            x = torch.randn((total, 2, 64), generator=gen, device=dev)
            kc = (c2.sqrt() * uu + (1 - c2).sqrt() * x).to(torch.float8_e4m3fn).view(total, 1, 2, 64)
            vc = torch.randn((total, 2, 64), generator=gen, device=dev).to(torch.float8_e4m3fn).view(total, 1, 2, 64)
            del x
            coef = torch.randn((T, 4), generator=gen, device=dev)
            scl = torch.ones((Bt, L, 1), device=dev)
            if 1 < L <= 8:
                scl[:, 1:] = 0.6
            scl = scl.reshape(T, 1)
            stream = (scl * (0.7 * mean + math.sqrt(0.9 / 4) * coef @ shared)
                      + (1 - 0.9 * scl * scl).sqrt() * torch.randn((T, 8192), generator=gen, device=dev))
            attn_input = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
            data = {"stream": stream, "attn_input": attn_input, "positions": positions, "cache_loc": cache_loc,
                    "cache_seqlens": (seq + L).to(torch.int32), "cu_seqlens_q": torch.arange(0, T + 1, L, dtype=torch.int32, device=dev),
                    "scheduler_metadata": None, "k_cache": kc, "v_cache": vc,
                    "k_scale": torch.tensor(1.0, device=dev), "v_scale": torch.tensor(1.0, device=dev),
                    "page_table": page_table, "seq_lens": seq.to(torch.int32),
                    "local_start": torch.tensor([0], dtype=torch.int32, device=dev),
                    "config": {"batch": Bt, "q_len": L, "tokens": T, "hidden": 8192, "num_q_heads": 16, "num_kv_heads": 2,
                               "head_dim": 64, "page_size": 1, "window": window, "rope_theta": 500000.0 if window else 0.0,
                               "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0, "n_experts": 256,
                               "top_k": 8, "local_experts": 32}}
            ids = kernel_fn(data, st)[2]
            torch.cuda.synchronize()
            pairs = torch.bincount((ids.long() // 32).flatten(), minlength=8)
            ls = 32 * int(pairs.argmax().item())
            data["local_start"].fill_(ls)
            ids = kernel_fn(data, st)[2]
            torch.cuda.synchronize()
            loc = ids[(ids >= ls) & (ids < ls + 32)].long() - ls
            cnt = sorted([c for c in torch.bincount(loc, minlength=32).tolist() if c], reverse=True)
            print(f"M8IL {tag}: local routes {sum(cnt)} over {len(cnt)} experts {cnt} ({28.3 * len(cnt):.0f} MB)", flush=True)
            s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_):
                for _ in range(2):
                    sk.gstamp(tst); kernel_fn(data, st)
            torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                sk.gstamp(tst)
                kernel_fn(data, st)
            torch.cuda.synchronize()
            report(tag, g.replay, T, t_layer=True)
            del g, data, kc, vc
            torch.cuda.empty_cache()
    finally:
        g_["_moe8_mod"] = old_mod
        g_["_MOE8_MAXT"] = old_maxt
        g_["_M8DYN"] = old_dyn
    # ---- standalone on the same node (as make_m8ph.py)
    w2q = st["mw2q"]
    z = torch.zeros((256, 4096), dtype=torch.float32, device=dev)
    ls_t = torch.tensor([0], dtype=torch.int32, device=dev)
    E0 = torch.empty(0, device=dev)
    E0i = torch.zeros(4, device=dev, dtype=torch.int32)
    gen2 = torch.Generator(device=dev).manual_seed(5)
    for case, (T, sets) in {"standalone d1e2": (1, [[3, 17]]),
                            "standalone v1e7": (8, [[1, 4], [4], [7, 9], [1], [12, 20], [4, 30], [9], [20, 1]])}.items():
        ids = torch.empty((T, 8), dtype=torch.int32)
        for t in range(T):
            loc = list(sets[t])
            rest = torch.randperm(224, generator=torch.Generator().manual_seed(t)).tolist()[: 8 - len(loc)]
            ids[t] = torch.tensor(loc + [32 + v for v in rest], dtype=torch.int32)
        ids = ids.to(dev)
        xx = torch.randn((T, 4096), generator=gen2, device=dev).to(torch.bfloat16)
        wts = torch.rand((T, 8), generator=gen2, device=dev) + 0.1
        out8 = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
        def run8():
            m.moe8_run(xx, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G, E0, E0, E0, E0, wts, E0i)
            m.moe8c_run(z, ids, ls_t, wts, st["post_w32"], out8, E0, E0, st["mgs2"], E0)
        s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_):
            run8(); run8()
        torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run8()
        torch.cuda.synchronize()
        report(case, g.replay, T)
        del g
    z.zero_()
    print(f"M8IL done ({time.time() - t_w:.0f} s)", flush=True)
'''
i = s.index("\n\ndef _unpermute_quads(")
s = s[:i] + PROBE + s[i:]
old = "    _lt_tune(st, dev)\n    return st\n"
assert s.count(old) == 1
s = s.replace(old, "    _lt_tune(st, dev)\n    try:\n        _m8il_probe(st)\n    except Exception as _e:\n        import traceback\n        print('M8IL failed:', repr(_e), traceback.format_exc()[-2000:], flush=True)\n    return st\n")
s = re.sub(r'"muse_layer_(v\d+)(_attn|_moe|_m8|_uk)?"', lambda m: f'"muse_layer_{m.group(1)}il{m.group(2) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
