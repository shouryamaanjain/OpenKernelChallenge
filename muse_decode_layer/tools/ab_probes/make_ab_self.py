"""Self A/B probe: out = src + a probe at the end of prepare() timing every scored shape for several variants of src
(Python globals set during graph capture; the first variant is the baseline), judge-style (synthetic soft/agentic inputs,
cold L2, graph replays, variants alternating). usage: python make_ab_self.py src.py out.py reps '[("A", {}), ("B", {...})]'"""
import re, sys
SRC, OUT = sys.argv[1:3]
REPS = int(sys.argv[3])
VARS = sys.argv[4]
s = open(SRC).read()
PROBE = r'''

def _ab_probe(st):
    import types, statistics, time, math
    t_start = time.time()
    dev = "cuda"
    flush = torch.empty(64 << 20, dtype=torch.float32, device=dev).fill_(1.0)
    gen = torch.Generator(device=dev).manual_seed(4321)
    mean = torch.randn(8192, generator=gen, device=dev)
    mean = mean / mean.norm() * 8192 ** 0.5
    shapes = [("decode 1", 1, 1), ("decode 16", 16, 1), ("decode 32", 32, 1),
              ("verify 1", 1, 8), ("verify 16", 16, 8), ("verify 32", 32, 8)]
    res = {}
    for lname, Bt, L in shapes:
        for layer in ("sliding", "full"):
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
            pp = (seq + L).tolist()
            o = 0
            for b in range(Bt):
                page_table[b, :pp[b]] = perm[o:o + pp[b]]
                o += pp[b]
            positions = (seq[:, None] + torch.arange(L, device=dev)).reshape(-1)
            cache_loc = torch.gather(page_table.long(), 1, positions.view(Bt, L)).reshape(-1)
            uu = torch.randn((2, 64), generator=gen, device=dev)
            uu = uu * torch.rsqrt(uu.pow(2).mean(-1, keepdim=True))
            lo, hi = (0.3, 0.75) if layer == "sliding" else (0.5, 0.62)
            c2 = lo + (hi - lo) * torch.rand((2, 1), generator=gen, device=dev)
            kc = torch.empty((total, 1, 2, 64), dtype=torch.float8_e4m3fn, device=dev)
            vc = torch.empty((total, 1, 2, 64), dtype=torch.float8_e4m3fn, device=dev)
            for at in range(0, total, 1 << 20):
                n = min(1 << 20, total - at)
                x = torch.randn((n, 2, 64), generator=gen, device=dev)
                kc.view(-1, 2, 64)[at:at + n] = (c2.sqrt() * uu + (1 - c2).sqrt() * x).to(torch.float8_e4m3fn)
                vc.view(-1, 2, 64)[at:at + n] = torch.randn((n, 2, 64), generator=gen, device=dev).to(torch.float8_e4m3fn)
            stream = 0.7 * mean + 0.7 * torch.randn((T, 8192), generator=gen, device=dev)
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
            graphs = []
            for vname, vmod, vset in _AB_VARIANTS():
                g_ = globals()
                saved = {k: g_[k] for k in vset}
                g_.update(vset)
                fn = lambda d: kernel_fn(d, st)
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        fn(data)
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    fn(data)
                torch.cuda.synchronize()
                g_.update(saved)
                graphs.append(g)
            for g in graphs:
                for _ in range(3):
                    g.replay()
            torch.cuda.synchronize()
            nv = len(graphs)
            ts = [[] for _ in range(nv)]
            rat = [[] for _ in range(nv)]
            for r in range(__REPS__):
                order = [(r + i) % nv for i in range(nv)]
                if r % 2: order = order[::-1]
                t = [0.0] * nv
                for i in order:
                    flush.sum()
                    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                    e0.record(); graphs[i].replay(); e1.record()
                    torch.cuda.synchronize()
                    t[i] = e0.elapsed_time(e1) * 1000.0
                for i in range(nv):
                    ts[i].append(t[i]); rat[i].append(t[i] / t[0])
            med = [statistics.median(x) for x in ts]
            rr = [statistics.median(x) for x in rat]
            res[(lname, layer)] = (med, rr)
            names = [v[0] for v in _AB_VARIANTS()]
            print(f"AB {lname:9s} {layer:7s}: " + "  ".join(f"{names[i]} {med[i]:7.1f}" + (f" ({rr[i]:.4f})" if i else "") for i in range(nv)), flush=True)
            del graphs, kc, vc, data
            torch.cuda.empty_cache()
    names = [v[0] for v in _AB_VARIANTS()]
    for i in range(1, len(names)):
        lg = []
        line = []
        for lname, _, _ in shapes:
            ms, rs = res[(lname, "sliding")]
            mf, rf = res[(lname, "full")]
            a = 46 * ms[0] + 16 * mf[0]
            b = 46 * ms[0] * rs[i] + 16 * mf[0] * rf[i]
            lg.append(math.log(a / b))
            line.append(f"{lname} {a / b:.4f}")
        print(f"AB speedup {names[i]} over {names[0]}: " + ", ".join(line) + f" | geomean {math.exp(sum(lg) / len(lg)):.4f}", flush=True)
    print(f"AB done ({time.time() - t_start:.0f} s)", flush=True)
'''
PROBE = PROBE.replace("__REPS__", str(REPS))
PROBE += """

def _AB_VARIANTS():
    return [(n, None, d) for n, d in """ + "VARS_PLACEHOLDER" + """]
"""
PROBE = PROBE.replace("VARS_PLACEHOLDER", VARS)
i = s.index("\n\ndef _unpermute_quads(")
s = s[:i] + PROBE + s[i:]
old = "    _lt_tune(st, dev)\n    return st\n"
assert s.count(old) == 1
s = s.replace(old, "    _lt_tune(st, dev)\n    try:\n        _ab_probe(st)\n    except Exception as _e:\n        import traceback\n        print('AB failed:', repr(_e), traceback.format_exc()[-2000:], flush=True)\n    return st\n")
s = re.sub(r'"muse_layer_(v\d+)(_attn|_moe|_pj)?"', lambda m: f'"muse_layer_{m.group(1)}ab{m.group(2) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
