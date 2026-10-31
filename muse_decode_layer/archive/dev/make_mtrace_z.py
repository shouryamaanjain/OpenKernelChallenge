# H200 in-layer MoE trace probe: out = src (v272+) with the moe builds compiled with -DMOE_TRACE -DMOE_IT (_MOEX bit 2)
# and a probe at the end of prepare() that runs judge-like d16 / d32 inputs (the A/B probe's generator, local_start as the
# judge sets it) cold-L2, reads the moe kernel's per-CTA globaltimer stamps (g_trace: slot 0 entry, 2 first data,
# 10+i item i start | kind (1 A-W13, 2 A-W2, 3 W-W13, 4 W-W2), 4 reducer done, 5 / 6 / 7 end) and prints a summary:
# per shape the CTA end spread, item counts / durations by kind, and the latest CTAs' item sequences.
# usage: python make_mtrace.py src.py out.py
import sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


# host read-out of g_trace (no-op without MOE_TRACE)
rep('''void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, torch::Tensor ls, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, torch::Tensor prevr,
                 int64_t grid, int64_t rr, torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss,
                 torch::Tensor wm, int64_t wm_U, int64_t wm_G, int64_t wm_n, int64_t wm_stride, int64_t wm_bytes,
                 int64_t amax, torch::Tensor addend) {
  Params p;''', '''void moe_get_trace(torch::Tensor out) {
#ifdef MOE_TRACE
  cudaMemcpyFromSymbol(out.data_ptr(), g_trace, sizeof(g_trace));
#endif
}
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, torch::Tensor ls, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, torch::Tensor prevr,
                 int64_t grid, int64_t rr, torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss,
                 torch::Tensor wm, int64_t wm_U, int64_t wm_G, int64_t wm_n, int64_t wm_stride, int64_t wm_bytes,
                 int64_t amax, torch::Tensor addend) {
  Params p;''')
rep('''                 int64_t amax, torch::Tensor addend);
"""
_moe = None''', '''                 int64_t amax, torch::Tensor addend);
void moe_get_trace(torch::Tensor out);
"""
_moe = None''')
rep('''cuda_sources=MOE_SRC, functions=["moe_forward"],''', '''cuda_sources=MOE_SRC, functions=["moe_forward", "moe_get_trace"],''')
rep('''    if (x & 16) and "-DDBG_NOW" not in f:
        f = f + ["-DWSTEP8"]   # v288: W token variants in steps of 8, one pass up to 72 tokens
    return f''', '''    if (x & 16) and "-DDBG_NOW" not in f:
        f = f + ["-DWSTEP8"]   # v288: W token variants in steps of 8, one pass up to 72 tokens
    if x & 4:   # trace builds (dev/make_mtrace.py)
        f = f + ["-DMOE_TRACE", "-DMOE_IT"]
    return f''')
rep('''_MOEX = int(os.environ.get("MUSE_MOEX", "16"))''', '''_MOEX = int(os.environ.get("MUSE_MOEX", "20"))''')

PROBE = r'''

def _mt_probe(st):
    import math, time, statistics
    dev = "cuda"
    flush = torch.empty(64 << 20, dtype=torch.float32, device=dev).fill_(1.0)
    gen = torch.Generator(device=dev).manual_seed(4321)
    _gb = torch.Generator().manual_seed(5354)
    mean = torch.randn((8192,), generator=_gb).to(dev)
    shared = torch.randn((4, 8192), generator=_gb).to(dev)
    names = {1: "a", 2: "A", 3: "w", 4: "W"}
    for lname, Bt, L, layer in (("v16", 16, 8, "sliding"), ("v32", 32, 8, "sliding"), ("v32", 32, 8, "full"), ("d32", 32, 1, "sliding")):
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
        _ids = kernel_fn(data, st)[2]
        torch.cuda.synchronize()
        _pairs = torch.bincount((_ids.long() // 32).flatten(), minlength=8)
        data["local_start"].fill_(32 * int(_pairs.argmax().item()))
        torch.cuda.synchronize()
        ls = int(data["local_start"].item())
        mod = _moe_mod(_moe_bk(T))
        tr = torch.zeros(132 * 128, dtype=torch.int64)
        runs = []
        for rep_ in range(2):
            out = kernel_fn(data, st)
            flush.mul_(1.0001)
            torch.cuda.synchronize()
            out = kernel_fn(data, st)
            torch.cuda.synchronize()
            mod.moe_get_trace(tr)
            runs.append(tr.clone().view(132, 128).tolist())
        ids = out[2].long().flatten()
        loc = ids[(ids >= ls) & (ids < ls + 32)] - ls
        cnt = sorted(torch.bincount(loc, minlength=32).tolist(), reverse=True)
        print(f"MT {lname} {layer}: experts {sum(1 for c in cnt if c)} routes {sum(cnt)} tokens/expert {[c for c in cnt if c]}", flush=True)
        for ri, R in enumerate(runs[1:], 1):
            t0 = min(R[c][0] for c in range(132) if R[c][0])
            ends, items_by_kind, seqs, pro = [], {}, [], []
            for c in range(132):
                row = R[c]
                if not row[0]:
                    continue
                end = max(row[4], row[5], row[6], row[7])
                # item stamps are COMPLETIONS: item j runs from the previous completion (item 0: first data) to its stamp
                its = sorted(((row[10 + i] & ~7), row[10 + i] & 7) for i in range(100) if row[10 + i] and (row[10 + i] & ~7) >= row[0] - 2000)
                ends.append(((end - t0) / 1000.0, c))
                start0 = row[2] if row[2] else row[0]
                prev = start0
                durs = []
                for (t, k) in its:
                    d = (t - prev) / 1000.0
                    items_by_kind.setdefault(k, []).append(d)
                    durs.append((d, k, (t - t0) / 1000.0))
                    prev = t
                seqs.append((end, c, [(names.get(k, str(k)), round((t - t0) / 1000.0, 1)) for t, k in its],
                             round((row[2] - t0) / 1000.0, 1) if row[2] else -1, durs, (end - start0) / 1000.0))
                def rel(slot):
                    return (row[slot] - row[0]) / 1000.0 if row[slot] and row[slot] >= row[0] else float("nan")
                pro.append((rel(115), rel(114), rel(2), rel(112), (end - row[0]) / 1000.0))
            ends.sort()
            e = [x for x, _ in ends]
            line = f"MT {lname} {layer} run {ri}: CTA end min {e[0]:.1f} med {e[len(e) // 2]:.1f} p90 {e[int(len(e) * 0.9)]:.1f} max {e[-1]:.1f} us |"
            for k, v in sorted(items_by_kind.items()):
                v = sorted(v)
                line += f" {names.get(k, k)}: n {len(v)} med {v[len(v) // 2]:.2f} sum {sum(v):.0f}"
            print(line, flush=True)
            import math as _m
            def med_(xs):
                xs = sorted(x for x in xs if not _m.isnan(x))
                return xs[len(xs) // 2] if xs else float("nan")
            print(f"MT   prologue (us after each CTA's entry, medians): first weights requested(115) {med_([x[0] for x in pro]):.2f} | gate(114) {med_([x[1] for x in pro]):.2f} | first data(2) {med_([x[2] for x in pro]):.2f} | (112) {med_([x[3] for x in pro]):.2f} | end {med_([x[4] for x in pro]):.1f}", flush=True)
            if ri == 1:
                seqs.sort()
                med = {k: sorted(v)[len(v) // 2] for k, v in items_by_kind.items()}
                holes, hole_tot, span_tot, busy_tot = [], 0.0, 0.0, 0.0
                for end, c, its, fd, durs, span in seqs:
                    span_tot += span
                    for j, (d, k, t) in enumerate(durs):
                        m = med.get(k, 1.0)
                        busy_tot += min(d, 1.5 * m + 0.5)
                        if d > 1.5 * m + 0.5:
                            holes.append((d - m, c, j, names.get(k, str(k)), t))
                            hole_tot += d - m
                holes.sort(reverse=True)
                print(f"MT   holes (own-kind durations > 1.5 x median): total {hole_tot:.0f} CTA-us of {span_tot:.0f} after first data ({100 * hole_tot / span_tot:.1f}%), count {len(holes)}; data0 med {sorted(fd for _, _, _, fd, _, _ in seqs)[len(seqs) // 2]}", flush=True)
                for d, c, j, kn, t in holes[:8]:
                    print(f"MT   hole {d:5.1f} us cta {c} item {j} ({kn} completing at {t})", flush=True)
                for end, c, its, fd, durs, span in seqs[-2:] + seqs[:1]:
                    print(f"MT   cta {c} end {(end - t0) / 1000.0:.1f} data0 {fd} n {len(its)} items " + " ".join(f"{k}{t}" for k, t in its), flush=True)
'''
k = s.index("\n\ndef _unpermute_quads(")
s = s[:k] + PROBE + s[k:]
rep("    _lt_tune(st, dev)\n    return st\n", "    _lt_tune(st, dev)\n    try:\n        _mt_probe(st)\n    except Exception as _e:\n        import traceback\n        print('MT failed:', repr(_e), traceback.format_exc()[-2000:], flush=True)\n    return st\n")
s = s.replace('"muse_layer_v272"', '"muse_layer_v272mt"').replace('"muse_layer_v272_attn"', '"muse_layer_v272mt_attn"')
s = s.replace('"muse_layer_v268_moe"', '"muse_layer_v268mt_moe"')
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
