"""H200 moe8 knob A/B with in-layer phase stamps (fork B): out = src + a probe at the end of prepare() that compiles the
layer's own moe8 source with -DM8_TRACE once, swaps it into the layer and, for every shape (d1 s/f, v1 s/f) and knob
config, captures the whole layer graph (judge-style inputs as make_m8il.py: residual-stream basis, local_start = the
busiest range); then replays them INTERLEAVED (rep -> shape -> config, 256 MB flush before each) so every config sees the
same node and drift. Prints per shape and config: replay event median (us), moe8 entry after the layer start, and moe8's
own stamps (us after its first CTA entry, median over replays of the per-CTA median / max): first stage data, W13(0)
end, loop end, exit, moe8c end. The knobs are runtime grid bits, so one compiled module serves all configs.
usage: python make_m8ab.py src.py out.py '[("A", {}), ("B", {"_M8ETMA": 1}), ...]' [reps]"""
import re, sys, ast

SRC, OUT, CFG = sys.argv[1:4]
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 24
ast.literal_eval(CFG)
s = open(SRC).read()

PROBE = r'''

_M8AB_STAMP_SRC = """
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void m8ab_stamp_k(unsigned long long* p) {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); p[0] = t;
}
void gstamp(torch::Tensor t) {
  m8ab_stamp_k<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>((unsigned long long*)t.data_ptr());
}
"""
_M8AB_CFG = __CFG__
_M8AB_REPS = __REPS__


def _m8ab_probe(st):
    import statistics, time, math
    t_w = time.time()
    dev = "cuda"
    src_ = MOE8_SRC
    _o = "        if (kk < 16) M8T(32 + kk);\n"
    if src_.count(_o) == 1 and "const bool dry = k < 0;" in src_:   # the dry W2 pass ends in slot 50
        src_ = src_.replace(_o, "        if (dry) M8T(50); else if (kk < 16) M8T(32 + kk);\n")
    m = load_inline("muse_m8ab_probe", cpp_sources=MOE8_CPP, cuda_sources=src_,
                    functions=["moe8_run", "moe8c_run", "moe8_trace"],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DM8_TRACE", "-DM8_TRK=99"], verbose=False)
    sk = load_inline("muse_m8ab_stamp", cpp_sources="void gstamp(torch::Tensor t);", cuda_sources=_M8AB_STAMP_SRC,
                     functions=["gstamp"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    print(f"M8AB compiled in {time.time() - t_w:.0f} s; configs {_M8AB_CFG}", flush=True)
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    tr = torch.zeros(264 * 64, dtype=torch.int64)
    tst = torch.zeros(4, dtype=torch.int64, device=dev)
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    slots = {"tables": 2, "TMA0": 49, "dry end": 50, "data0": 48, "W13(0)": 3, "W13(1)": 5, "W2(0)": 32, "loop end": 59,
             "exit": 60, "moe8c end": 63}
    gen = torch.Generator(device=dev).manual_seed(4321)
    _gb = torch.Generator().manual_seed(5354)
    mean = torch.randn((8192,), generator=_gb).to(dev)
    shared = torch.randn((4, 8192), generator=_gb).to(dev)
    g_ = globals()
    old_mod = g_["_moe8_mod"]
    g_["_moe8_mod"] = lambda: m
    keys = sorted({k for _, d in _M8AB_CFG for k in d})
    saved = {k: g_[k] for k in keys}
    graphs = []   # (shape tag, T, [(cfg name, graph, data)])
    try:
        for tag, Bt, L, layer in (("d1 sliding", 1, 1, "sliding"), ("d1 full", 1, 1, "full"),
                                  ("v1 sliding", 1, 8, "sliding"), ("v1 full", 1, 8, "full")):
            T, ctx = Bt * L, 80000
            window = 2048 if layer == "sliding" else 0
            seq = torch.full((Bt,), ctx, dtype=torch.int64, device=dev)
            max_pages = ctx + L
            total = Bt * max_pages
            perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
            page_table = torch.full((Bt, max_pages), -1, dtype=torch.int32, device=dev)
            page_table[0, :ctx + L] = perm[:ctx + L]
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
            print(f"M8AB {tag}: local routes {sum(cnt)} over {len(cnt)} experts {cnt}", flush=True)
            row = []
            pool = None   # one memory pool per shape: every config's graph gets the same intermediate addresses
            for nm, kv in _M8AB_CFG:
                for k in keys:
                    g_[k] = kv.get(k, saved[k])
                s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s_):
                    for _ in range(2):
                        sk.gstamp(tst); kernel_fn(data, st)
                torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    sk.gstamp(tst)
                    kernel_fn(data, st)
                torch.cuda.synchronize()
                if pool is None:
                    pool = g.pool()
                row.append((nm, g))
                for k in keys:
                    g_[k] = saved[k]
            graphs.append((tag, T, row, data))
        acc = {}
        for r in range(_M8AB_REPS):
            for tag, T, row, data in graphs:
                for nm, g in row:
                    flush.sum(); torch.cuda.synchronize()
                    a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a_.record(); g.replay(); b_.record(); torch.cuda.synchronize()
                    d = acc.setdefault((tag, nm), {"ev": [], "ent": []})
                    d["ev"].append(a_.elapsed_time(b_) * 1e3)
                    m.moe8_trace(tr)
                    v = tr.view(264, 64).double()
                    e0 = v[:G, 0]
                    if not (e0 > 0).any():
                        continue
                    t0 = e0[e0 > 0].min()
                    d["ent"].append((t0.item() - float(tst[0].item())) / 1000.0)
                    for sn, sl in slots.items():
                        col = v[:T, sl] if sl >= 61 else v[:G, sl]
                        col = col[col > 0]
                        if len(col) == 0:
                            continue
                        dd = (col - t0) / 1000.0
                        d.setdefault(sn, ([], []))
                        d[sn][0].append(dd.median().item()); d[sn][1].append(dd.max().item())
        for tag, T, row, data in graphs:
            base = None
            for nm, g in row:
                d = acc[(tag, nm)]
                ev = statistics.median(d["ev"])
                base = ev if base is None else base
                parts = [f"event {ev:7.2f} ({ev / base:.4f})", f"entry {statistics.median(d['ent']):6.2f}"]
                for sn in slots:
                    if sn in d and d[sn][0]:
                        parts.append(f"{sn} {statistics.median(d[sn][0]):6.2f}/{statistics.median(d[sn][1]):6.2f}")
                print(f"M8AB {tag:10s} {nm:6s} " + " | ".join(parts), flush=True)
    finally:
        g_["_moe8_mod"] = old_mod
        for k in keys:
            g_[k] = saved[k]
        graphs.clear()
    print(f"M8AB done ({time.time() - t_w:.0f} s)", flush=True)
'''
PROBE = PROBE.replace("__CFG__", CFG).replace("__REPS__", str(REPS))
i = s.index("\n\ndef _unpermute_quads(")
s = s[:i] + PROBE + s[i:]
old = "    _lt_tune(st, dev)\n    return st\n"
assert s.count(old) == 1
s = s.replace(old, "    _lt_tune(st, dev)\n    try:\n        _m8ab_probe(st)\n    except Exception as _e:\n        import traceback\n        print('M8AB failed:', repr(_e), traceback.format_exc()[-2000:], flush=True)\n    return st\n")
s = re.sub(r'"muse_layer_(v\d+)(_attn|_moe|_m8|_uk)?"', lambda m: f'"muse_layer_{m.group(1)}ab{m.group(2) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
