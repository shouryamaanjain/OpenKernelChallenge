# Build scratch/runs31/probe_rdtl2.py = sub_v111 + rd per-CTA timelines ([rdtl] lines, -DRD_TL) for the tuner's rd
# picks at m = 1 / 8 / 16 (qkv vs pooler vs o: why does qkv carry ~0.5-0.7 us more fixed cost on the H200?).
import re, sys
src = open('scratch/runs31/sub_v111.py').read()
n0 = len(src)
src = src.replace('load_inline("muse_proj_v111"', 'load_inline("muse_proj_rdtl2"', 1)
assert 'muse_proj_rdtl2' in src
src = src.replace('"-DRD_ESR=16", "-DRRC_POST"]', '"-DRD_ESR=16", "-DRRC_POST", "-DRD_TL", "-DRD_TL3"]', 1)
assert '"-DRD_TL3"]' in src
src = src.replace('functions=["sk15_run",', 'functions=["rd_tl_get", "sk15_run",', 1)
src = src.replace('std::vector<int64_t> occ_info(int64_t threads, int64_t smem);',
                  'std::vector<int64_t> occ_info(int64_t threads, int64_t smem);\ntorch::Tensor rd_tl_get(int64_t n);', 1)
assert 'torch::Tensor rd_tl_get(int64_t n);' in src
HOOK = r'''
RD_TLS = [("qkv_gate", 1), ("pooler", 1), ("o", 1), ("qkv_gate", 8), ("pooler", 8), ("unpooler", 8), ("qkv_gate", 16), ("pooler", 16)]
RD_TL_EXTRA = [("qkv_gate", 1, ("rd", 1, 1, 4, 4, 549)), ("pooler", 1, ("rd", 1, 1, 16, 1, 229)), ("qkv_gate", 1, ("rd", 1, 1, 16, 1, 229))]


def _rd_timelines(st, weights):
    """[rdtl] H200 diagnostic: rd per-CTA globaltimer timelines (us from the first CTA start, min/median/p90/max over
    CTAs, median over 5 cold-L2 runs): 0 start, 1 first ST group done, 2 loop end, 3 partials in smem, 4 end; per
    number of CTAs sharing the SM."""
    import collections
    ext = _get_ext()
    dev = weights["qkv_gate"].device
    fl = torch.empty(64 << 20, dtype=torch.float32, device=dev)
    todo = [(l, m, st["choice"].get((l, m))) for (l, m) in RD_TLS] + RD_TL_EXTRA
    for (layer, m, ch) in todo:
        try:
            if ch is None or ch[0] != "rd" or (layer, ch) not in st["plans"] and (layer + "_s", ch) not in st["plans"]:
                print(f"[rdtl] {layer} m={m}: {ch} not an rd candidate here", flush=True)
                continue
            N, K = weights[layer].shape
            n = 1024 if (layer == "unpooler" and m <= 8) else N
            x = torch.randn(m, K, device=dev).to(torch.bfloat16)
            out = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
            runs = []
            for rep in range(6):
                before = ext.rd_tl_get(16384).view(16384, 8).clone()
                fl.sum(); torch.cuda.synchronize()
                _run(st, layer, ch, x, out); torch.cuda.synchronize()
                after = ext.rd_tl_get(16384).view(16384, 8)
                if rep == 0:
                    continue
                sel = (after[:, 0] != before[:, 0]) & (after[:, 0] > 0)
                runs.append(after[sel].double())
            G = min(r.shape[0] for r in runs)
            runs = [r[:G] for r in runs]
            sm = runs[-1][:, 5].long()
            cols = [0, 1, 2, 3, 4, 6]
            rel = torch.stack([(r[:, cols] - r[:, 0].min()) / 1e3 for r in runs]).median(dim=0).values
            cnt = collections.Counter(sm.tolist())
            per = torch.tensor([cnt[int(s)] for s in sm])
            def q(v):
                return "/".join(f"{v.quantile(z).item():.2f}" for z in (0.0, 0.5, 0.9, 1.0))
            print(f"[rdtl] {layer} m={m} {ch}: CTAs {G} SMs {len(cnt)} | start {q(rel[:, 0])} | first {q(rel[:, 1])} | preVE {q(rel[:, 5])} | loopend {q(rel[:, 2])} | red {q(rel[:, 3])} | end {q(rel[:, 4])}", flush=True)
            for c in sorted(set(per.tolist())):
                s_ = per == c
                print(f"[rdtl]    {int(s_.sum())} CTAs on SMs with {c} CTA(s): first {q(rel[s_, 1])} | preVE {q(rel[s_, 5])} | loopend {q(rel[s_, 2])} | red {q(rel[s_, 3])} | end {q(rel[s_, 4])}", flush=True)
        except Exception as e:
            print(f"[rdtl] {layer} m={m} {ch} failed: {str(e)[:200]}", flush=True)

'''
i = src.index('\ndef prepare(')
src = src[:i] + '\n' + HOOK + src[i:]
old = '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    return st
'''
assert src.count(old) == 1
src = src.replace(old, '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    try:
        _rd_timelines(st, weights)
    except Exception as _e:
        print(f"[rdtl] failed: {str(_e)[:120]}", flush=True)
    return st
''')
old_c = "    ('qkv_gate', 1): [('rd', 1, 1, 16, 1, 8389221), ('rd', 1, 1, 16, 1, 137447342197), ('rd', 1, 1, 16, 1, 8388725)],"
assert src.count(old_c) == 1
src = src.replace(old_c, "    ('qkv_gate', 1): [('rd', 1, 1, 16, 1, 8389221), ('rd', 1, 1, 16, 1, 137447342197), ('rd', 1, 1, 16, 1, 8388725), ('rd', 1, 1, 16, 1, 229), ('rd', 1, 1, 4, 4, 549)],")
open('scratch/runs31/probe_rdtl2.py', 'w').write(src)
print(n0, len(src))
