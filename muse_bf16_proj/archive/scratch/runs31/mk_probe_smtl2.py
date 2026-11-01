# Build scratch/runs31/probe_smtl.py = sub_v118 + rd per-CTA timelines (-DRD_TL) for the rd picks at pooler / qkv m=1 / 8:
# is the ~0.77 us tail (max - median CTA end on the H200, probe_rdtl2) tied to particular SMs (consistent across runs) or
# random DRAM variance? [smtl] lines: per-run CTA-end spread, split-half Spearman correlation of per-SM end times, top-12
# slowest SM overlap between run halves, and the per-SM median end (pooler m=1) for offline analysis.
src = open('scratch/runs31/sub_v126.py').read()
src = src.replace('load_inline("muse_proj_v126"', 'load_inline("muse_proj_smtl2"', 1)
assert 'muse_proj_smtl2' in src
src = src.replace('"-DWQX_FCS_RELAXED"]', '"-DWQX_FCS_RELAXED", "-DRD_TL"]', 1)
assert '"-DRD_TL"]' in src
src = src.replace('functions=["sk15_run",', 'functions=["rd_tl_get", "sk15_run",', 1)
src = src.replace('std::vector<int64_t> occ_info(int64_t threads, int64_t smem);',
                  'std::vector<int64_t> occ_info(int64_t threads, int64_t smem);\ntorch::Tensor rd_tl_get(int64_t n);', 1)
assert 'torch::Tensor rd_tl_get(int64_t n);' in src
HOOK = r'''
SM_TLS = [("qkv_gate", 1), ("qkv_gate", 8), ("pooler", 1), ("pooler", 8), ("o", 1), ("unpooler", 1)]


def _sm_timelines(st, weights):
    """[smtl] H200: per-SM end times of the rd picks over 16 cold-L2 runs (is the CTA-end tail SM-specific?)."""
    ext = _get_ext()
    dev = weights["qkv_gate"].device
    fl = torch.empty(64 << 20, dtype=torch.float32, device=dev)
    for (layer, m) in SM_TLS:
        try:
            ch = st["choice"].get((layer, m))
            if ch is None or ch[0] != "rd":
                print(f"[smtl] {layer} m={m}: pick {ch} is not rd", flush=True)
                continue
            N, K = weights[layer].shape
            n = 1024 if (layer == "unpooler" and m <= 8) else N
            x = torch.randn(m, K, device=dev).to(torch.bfloat16)
            out = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
            per = []   # per run: tensor [132] of per-SM last CTA end (us from the run's first CTA start)
            spreads = []
            for rep in range(18):
                before = ext.rd_tl_get(16384).view(16384, 8).clone()
                fl.sum(); torch.cuda.synchronize()
                _run(st, layer, ch, x, out); torch.cuda.synchronize()
                after = ext.rd_tl_get(16384).view(16384, 8)
                if rep < 2:
                    continue
                sel = (after[:, 0] != before[:, 0]) & (after[:, 0] > 0)
                r = after[sel].double()
                t0 = r[:, 0].min()
                end = (r[:, 4] - t0) / 1e3
                sm = r[:, 5].long()
                v = torch.full((132,), float('nan'), dtype=torch.float64)
                for s_ in range(132):
                    msk = sm == s_
                    if msk.any():
                        v[s_] = end[msk].max()
                per.append(v)
                q = end.quantile(torch.tensor([0.5, 1.0], dtype=torch.float64))
                spreads.append((float(q[0]), float(q[1])))
            P = torch.stack(per)   # [runs, 132]
            ok = ~torch.isnan(P).any(dim=0)
            A = P[0::2][:, ok].median(dim=0).values
            B = P[1::2][:, ok].median(dim=0).values
            ra, rb = A.argsort().argsort().double(), B.argsort().argsort().double()
            rho = float(((ra - ra.mean()) * (rb - rb.mean())).sum() / ((ra - ra.mean()).norm() * (rb - rb.mean()).norm()))
            ids = torch.arange(132)[ok]
            ta, tb = set(ids[A.argsort()[-12:]].tolist()), set(ids[B.argsort()[-12:]].tolist())
            med = P[:, ok].median(dim=0).values
            sp = torch.tensor(spreads)
            print(f"[smtl] {layer} m={m} {ch}: CTA end median {sp[:, 0].median():.2f} max {sp[:, 1].median():.2f} | per-SM end "
                  f"min/med/max {med.min():.2f}/{med.median():.2f}/{med.max():.2f} | split-half rho {rho:.2f} | top12 overlap {len(ta & tb)}/12 "
                  f"| slowest {sorted(ta & tb)}", flush=True)
            if layer == "pooler" and m == 1:
                full = P.median(dim=0).values
                print("[smtl] pooler m=1 per-SM median end: " + " ".join("nan" if torch.isnan(v_) else f"{v_:.2f}" for v_ in full), flush=True)
        except Exception as e:
            print(f"[smtl] {layer} m={m} failed: {str(e)[:200]}", flush=True)

'''
i = src.index('\ndef prepare(')
src = src[:i] + '\n' + HOOK + src[i:]
old = '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    return st
'''
assert src.count(old) == 1
src = src.replace(old, '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    try:
        _sm_timelines(st, weights)
    except Exception as _e:
        print(f"[smtl] failed: {str(_e)[:120]}", flush=True)
    return st
''')
open('scratch/runs31/probe_smtl2.py', 'w').write(src)
print(len(src))
