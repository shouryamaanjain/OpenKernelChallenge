# Build <dst> = <src: a submission (sub_v137bqx)> + rd per-CTA phase timelines on the judge GPU: -DRD_TL with the RDT
# stamps extended by clock64 (rd_ck: SM cycles, so phase durations inside a CTA are not limited by the ~0.26 us globaltimer
# step). [tl4] lines per small-m rd pick (pooler / qkv / o / unpooler at m = 1 / 8 / 16), median over 16 cold-L2 runs:
# CTA start skew (globaltimer), then per CTA (us from its own start, clock64 x ns/clk from the CTA's globaltimer span):
# first ST group done (warp 0), loop end before the VE pass, loop end, CTA partials in smem, end; median / p90 / max over
# CTAs. Answers where each small-m kernel spends its time on the H200 (start / loop / epilogue / tail).
#   python3 scratch/runs31/mk_probe_tl4.py scratch/runs31/sub_v137bqx.py scratch/runs31/probe_tl4.py muse_proj_tl4
import re, sys
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()


def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)


mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
sub1('"-DWQX_FCS_RELAXED"]', '"-DWQX_FCS_RELAXED", "-DRD_TL"]')
_fl = re.search(r'functions=\[', src)
assert _fl and src.count('functions=[') == 1
src = src[:_fl.end()] + '"rd_tl_get", "rd_ck_get", ' + src[_fl.end():]
sub1('std::vector<int64_t> occ_info(int64_t threads, int64_t smem);',
     'std::vector<int64_t> occ_info(int64_t threads, int64_t smem);\ntorch::Tensor rd_tl_get(int64_t n);\ntorch::Tensor rd_ck_get(int64_t n);')
sub1('''__device__ long long rd_tl[16384 * 8];
#define RDT(k) if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); rd_tl[blockIdx.x * 8 + (k)] = t_; }''',
     '''__device__ long long rd_tl[16384 * 8];
__device__ long long rd_ck[16384 * 8];   // the same stamps in SM cycles (clock64)
#define RDT(k) if (threadIdx.x == 0) { long long t_, c_; c_ = clock64(); asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); rd_tl[blockIdx.x * 8 + (k)] = t_; rd_ck[blockIdx.x * 8 + (k)] = c_; }''')
sub1('''  RDT(4)
}''', '''  RDT(4)
  RDT(7)   // (tl4) calibration: the cost of one stamp
}''')
sub1('''torch::Tensor rd_tl_get(int64_t n) {
  auto t = torch::empty({n * 8}, torch::dtype(torch::kInt64));
  cudaMemcpyFromSymbol(t.data_ptr(), rd::rd_tl, n * 8 * sizeof(long long));
  return t;
}''', '''torch::Tensor rd_tl_get(int64_t n) {
  auto t = torch::empty({n * 8}, torch::dtype(torch::kInt64));
  cudaMemcpyFromSymbol(t.data_ptr(), rd::rd_tl, n * 8 * sizeof(long long));
  return t;
}
torch::Tensor rd_ck_get(int64_t n) {
  auto t = torch::empty({n * 8}, torch::dtype(torch::kInt64));
  cudaMemcpyFromSymbol(t.data_ptr(), rd::rd_ck, n * 8 * sizeof(long long));
  return t;
}''')
HOOK = r'''
TL4_SHAPES = [("qkv_gate", 1), ("qkv_gate", 8), ("qkv_gate", 16), ("pooler", 1), ("pooler", 8), ("pooler", 16),
              ("o", 1), ("o", 8), ("o", 16), ("unpooler", 1), ("unpooler", 8), ("unpooler", 16)]


def _tl4(st, weights):
    """[tl4] H200: per-phase CTA timelines of the small-m rd picks (globaltimer + clock64), 16 cold-L2 runs."""
    ext = _get_ext()
    dev = weights["qkv_gate"].device
    fl = torch.empty(64 << 20, dtype=torch.float32, device=dev)
    jobs = []
    for (layer, m) in TL4_SHAPES:
        jobs.append((layer, m, st["choice"].get((layer, m)), "pick"))
        if layer == "qkv_gate" and m in (1, 8):   # + one VE-based BQ candidate (132 CTAs) next to the pick
            alt = [c for c in CANDS.get((layer, m), []) if c[0] == "rd" and len(c) > 5 and (c[5] >> 24) & 1 and not (c[5] >> 37) & 1
                   and c != st["choice"].get((layer, m))]
            if alt:
                jobs.append((layer, m, alt[0], "BQ alt"))
    for (layer, m, ch, tag) in jobs:
        try:
            if ch is None or ch[0] != "rd":
                print(f"[tl4] {layer} m={m}: pick {ch} is not rd", flush=True)
                continue
            N, K = weights[layer].shape
            n = 1024 if (layer == "unpooler" and m <= 8) else N
            x = torch.randn(m, K, device=dev).to(torch.bfloat16)
            out = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
            rows = []
            for rep in range(18):
                before = ext.rd_tl_get(16384).view(16384, 8).clone()
                fl.sum(); torch.cuda.synchronize()
                _run(st, layer, ch, x, out); torch.cuda.synchronize()
                g = ext.rd_tl_get(16384).view(16384, 8)
                c = ext.rd_ck_get(16384).view(16384, 8)
                if rep < 2:
                    continue
                sel = (g[:, 0] != before[:, 0]) & (g[:, 0] > 0)
                gg, cc_ = g[sel].double(), c[sel].double()
                t0 = gg[:, 0].min()
                skew = float((gg[:, 0].max() - t0) / 1e3)
                endg = (gg[:, 4] - t0) / 1e3
                span_ck = cc_[:, 4] - cc_[:, 0]
                okr = span_ck > 0
                nspc = float(((gg[okr, 4] - gg[okr, 0]) / span_ck[okr]).median())   # ns per SM clock (H200 ~0.5)
                ph = {}
                for k in (1, 6, 2, 3, 4):
                    d = (cc_[:, k] - cc_[:, 0]) * nspc / 1e3
                    d = d[(cc_[:, k] > 0)]
                    if len(d) == 0:
                        continue
                    q = d.quantile(torch.tensor([0.5, 0.9, 1.0], dtype=torch.float64))
                    ph[k] = (float(q[0]), float(q[1]), float(q[2]))
                cal = (cc_[:, 7] - cc_[:, 4])[(cc_[:, 7] > 0)] * nspc / 1e3
                ph[7] = (float(cal.median()), 0.0, 0.0) if len(cal) else (0.0, 0.0, 0.0)
                qe = endg.quantile(torch.tensor([0.5, 1.0], dtype=torch.float64))
                rows.append((skew, nspc, float(qe[0]), float(qe[1]), ph, int(sel.sum())))
            med = lambda vals: sorted(vals)[len(vals) // 2]
            skew = med([r[0] for r in rows]); nspc = med([r[1] for r in rows])
            e50 = med([r[2] for r in rows]); emax = med([r[3] for r in rows])
            parts = []
            for k, nm in ((1, "first"), (6, "loopVE"), (2, "loop"), (3, "smem"), (4, "end")):
                vs = [r[4][k] for r in rows if k in r[4]]
                if vs:
                    parts.append(f"{nm} {med([v[0] for v in vs]):.2f}/{med([v[1] for v in vs]):.2f}/{med([v[2] for v in vs]):.2f}")
            calv = med([r[4][7][0] for r in rows if 7 in r[4]])
            print(f"[tl4] {layer} m={m} {tag} {ch} ctas {rows[0][5]}: start skew {skew:.2f} | gt end med {e50:.2f} max {emax:.2f} | stamp {calv * 1e3:.0f} ns | "
                  f"ns/clk {nspc:.3f} | per CTA from its start (med/p90/max): " + " | ".join(parts), flush=True)
        except Exception as e:
            print(f"[tl4] {layer} m={m} failed: {str(e)[:200]}", flush=True)

'''
i = src.index('\ndef prepare(')
src = src[:i] + '\n' + HOOK + src[i:]
old = '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    return st
'''
sub1(old, '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    try:
        _tl4(st, weights)
    except Exception as _e:
        print(f"[tl4] failed: {str(_e)[:120]}", flush=True)
    return st
''')
# probe only: drop full-line // comments in the CUDA sources (not after a macro continuation) to stay under 1 MB
_ls = src.split('\n')
_keep = [l for i, l in enumerate(_ls) if not (l.lstrip().startswith('//') and not (i > 0 and _ls[i - 1].rstrip().endswith('\\')))]
src = '\n'.join(_keep)
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes')
