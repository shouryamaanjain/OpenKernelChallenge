"""H200 full-layer timeline probe: out = src + a probe at the end of prepare() that, for each scored shape (synthetic
inputs: dist soft, spread agentic, page 1), profiles cold-L2 graph replays with torch.profiler and prints each kernel's
median start / end (us after the replay's first kernel starts). Under PDL a kernel starts early, so the deltas between
consecutive END times are each kernel's contribution to the critical path.
usage: python make_tl.py src.py out.py"""
import re, sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()

PROBE = r'''

def _tl_probe(st):
    import statistics, collections, time, math
    from torch.profiler import profile, ProfilerActivity
    t_start = time.time()
    dev = "cuda"
    flush = torch.empty(64 << 20, dtype=torch.float32, device=dev).fill_(1.0)
    gen = torch.Generator(device=dev).manual_seed(4321)
    # the judge's residual-stream basis (a fixed mean direction + 4 shared directions, CPU generator seed 5354; its
    # router rows are aligned with this mean): routing then concentrates on hot experts as in the scored inputs
    _gb = torch.Generator().manual_seed(5354)
    mean = torch.randn((8192,), generator=_gb).to(dev)
    shared = torch.randn((4, 8192), generator=_gb).to(dev)
    shapes = [("d1", 1, 1), ("d16", 16, 1), ("d32", 32, 1), ("v1", 1, 8), ("v16", 16, 8), ("v32", 32, 8)]
    _sel = os.environ.get("TL_SHAPES")
    for lname, Bt, L in shapes:
        for layer in ("sliding", "full"):
            if _sel and f"{lname}{layer[0]}" not in _sel.split(","):
                continue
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
            coef = torch.randn((T, 4), generator=gen, device=dev)
            scl = torch.ones((Bt, L, 1), device=dev)
            if 1 < L <= 8:
                scl[:, 1:] = 0.6   # draft rows of a verify block keep 60% of the shared structure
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
            # local_start as the judge sets it (case_fields): the 32-expert range the routing sends the most pairs to
            _ids = kernel_fn(data, st)[2]
            torch.cuda.synchronize()
            _pairs = torch.bincount((_ids.long() // 32).flatten(), minlength=8)
            data["local_start"].fill_(32 * int(_pairs.argmax().item()))
            torch.cuda.synchronize()
            s_ = torch.cuda.Stream()
            s_.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_):
                for _ in range(2):
                    kernel_fn(data, st)
            torch.cuda.current_stream().wait_stream(s_)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                kernel_fn(data, st)
            torch.cuda.synchronize()
            for _ in range(3):
                flush.sum(); g.replay()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(12):
                    flush.sum(); g.replay()
                torch.cuda.synchronize()
            evs = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
            evs.sort(key=lambda e: e.time_range.start)
            reps, cur, seen = [], [], False
            for e in evs:
                if "reduce_kernel" in e.name and (e.time_range.end - e.time_range.start) > 20:
                    if cur and seen:
                        reps.append(cur)
                    cur = []; seen = True
                    continue
                cur.append(e)
            if cur and seen:
                reps.append(cur)
            n = collections.Counter(len(r) for r in reps).most_common(1)[0][0]
            rr = [r for r in reps if len(r) == n]
            parts = []
            prev_end = 0.0
            for i in range(n):
                st0 = statistics.median(r[i].time_range.start - r[0].time_range.start for r in rr)
                en = statistics.median(r[i].time_range.end - r[0].time_range.start for r in rr)
                nm = rr[0][i].name.replace("void ", "").replace("(anonymous namespace)::", "")
                nm = nm.split("(")[0].split("<")[0][:12]
                parts.append(f"{nm[:9]} {en:.1f}(+{en - prev_end:.1f})")
                prev_end = max(prev_end, en)
            span = statistics.median(r[-1].time_range.end - r[0].time_range.start for r in rr)
            print(f"TL {lname:3s} {layer:7s} span {span:6.1f} | " + " | ".join(parts), flush=True)
            # warm replays (no L2 flush in between; a tiny marker kernel separates them): cold - warm per kernel
            # = what cold code + cold small data cost on each kernel's critical-path increment
            mark = torch.zeros(1, device=dev)
            for _ in range(3):
                mark.add_(1.0); g.replay()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(12):
                    mark.add_(1.0); g.replay()
                torch.cuda.synchronize()
            evs = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
            evs.sort(key=lambda e: e.time_range.start)
            reps, cur, seen = [], [], False
            for e in evs:
                if "elementwise" in e.name and (e.time_range.end - e.time_range.start) < 20:
                    if cur and seen:
                        reps.append(cur)
                    cur = []; seen = True
                    continue
                cur.append(e)
            if cur and seen:
                reps.append(cur)
            try:
                n = collections.Counter(len(r) for r in reps).most_common(1)[0][0]
                rr = [r for r in reps if len(r) == n]
                parts = []
                prev_end = 0.0
                for i in range(n):
                    st0 = statistics.median(r[i].time_range.start - r[0].time_range.start for r in rr)
                    en = statistics.median(r[i].time_range.end - r[0].time_range.start for r in rr)
                    nm = rr[0][i].name.replace("void ", "").replace("(anonymous namespace)::", "")
                    nm = nm.split("(")[0].split("<")[0][:12]
                    parts.append(f"{nm[:9]} {en:.1f}(+{en - prev_end:.1f})")
                    prev_end = max(prev_end, en)
                span = statistics.median(r[-1].time_range.end - r[0].time_range.start for r in rr)
                print(f"TLW {lname:3s} {layer:7s} span {span:6.1f} | " + " | ".join(parts), flush=True)
            except Exception as _we:
                print("TLW failed", repr(_we), flush=True)
            del g, kc, vc, data
            torch.cuda.empty_cache()
    print(f"TL done ({time.time() - t_start:.0f} s)", flush=True)
'''
i = s.index("\n\ndef _unpermute_quads(") if "\n\ndef _unpermute_quads(" in s else s.index("\n\ndef prepare(weights):")
s = s[:i] + PROBE + s[i:]
old = "    _lt_tune(st, dev)\n    return st\n"
if s.count(old) != 1:   # v301+: a 'prepare done' print sits between the tuner and the return
    old = '    _lt_tune(st, dev)\n    print(f"prepare done in {_tp.time() - _tp0:.1f} s", flush=True)\n    return st\n'
if s.count(old) != 1:   # v339+: _sst_table between the tuner and the print
    old = '    _lt_tune(st, dev)\n    _sst_table(st, dev)\n    print(f"prepare done in {_tp.time() - _tp0:.1f} s", flush=True)\n    return st\n'
assert s.count(old) == 1
s = s.replace(old, old.split("    print(")[0].split("    return st")[0] + "    try:\n        _tl_probe(st)\n    except Exception as _e:\n        import traceback\n        print('TL failed:', repr(_e), traceback.format_exc()[-2000:], flush=True)\n    return st\n")
s = re.sub(r'"muse_layer_(v\d+)(_attn|_moe)?"', lambda m: f'"muse_layer_{m.group(1)}tl{m.group(2) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
