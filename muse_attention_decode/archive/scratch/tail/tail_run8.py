# global-time attn8q tail timeline: tail_run.py impl case [C] [ghz]
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci = int(sys.argv[2]); C = int(sys.argv[3]) if len(sys.argv) > 3 else 8
FL = int(sys.argv[5]) if len(sys.argv) > 5 else 1
GHZ = float(sys.argv[4]) if len(sys.argv) > 4 else 1.83
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
data = ref.generate_input(**case, device="cuda")
POOL = int(sys.argv[6]) if len(sys.argv) > 6 else 0
if POOL:
    pt = data["page_table"]; data["page_table"] = torch.where(pt >= 0, pt % POOL, pt)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): impl.kernel_fn(data); impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): impl.kernel_fn(data)
res = {k: [] for k in ("fq", "le_p50", "le_max", "push_max", "rx_p50", "rx_max", "done_max", "tail", "le_spread_cl", "rx_after_clpush", "done_after_rx", "push_dur")}
for r in range(20):
    (flush.sum() if FL else None); impl.PH.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    P = impl.PH.view(-1, 64).cpu().double()
    idx = (P[:, 63] > 0).nonzero().flatten()
    P = P[idx]
    gt0 = P[:, 63] - P[:, 63].min()
    def T(k):  # global us of stamp k per CTA (nan if missing)
        v = (P[:, k] - P[:, 0]) / (GHZ * 1000) + gt0 / 1000
        v[P[:, k] == 0] = float("nan")
        return v
    fq = torch.stack([T(1 + w) for w in range(4)], 1)
    le = torch.stack([T(5 + w) for w in range(4)], 1)
    pu = torch.stack([T(9 + w) for w in range(4)], 1)
    rx, dn = T(13), T(14)
    lemax = le.nan_to_num(-1).max(1).values; pumax = pu.nan_to_num(-1).max(1).values
    res["fq"].append(fq.nanmedian().item())
    res["le_p50"].append(lemax.median().item()); res["le_max"].append(lemax.max().item())
    res["push_max"].append(pumax.max().item())
    res["rx_p50"].append(rx.nanmedian().item()); res["rx_max"].append(rx.nan_to_num(-1).max().item())
    res["done_max"].append(dn.nan_to_num(-1).max().item())
    res["tail"].append(dn.nan_to_num(-1).max().item() - lemax.max().item())
    res["push_dur"].append((pumax - lemax).median().item())
    res.setdefault("rx_to_merged", []).append((T(15) - rx).nanmedian().item())
    res.setdefault("red_pass0", []).append((T(16) - T(15)).nanmedian().item())
    res.setdefault("pass0_to_loopend", []).append((dn - T(16)).nanmedian().item())
    res.setdefault("loopend_to_arrived", []).append((T(17) - dn).nanmedian().item())
    lastm = P[:, 18] > 0
    res.setdefault("n_last", []).append(int(lastm.sum()))
    res.setdefault("fin_loads", []).append((T(22) - T(18)).nanmedian().item())
    res.setdefault("fin_zero_gv", []).append((T(23) - T(22)).nanmedian().item())
    res.setdefault("fin_row8", []).append((T(19) - T(23)).nanmedian().item())
    res.setdefault("last_fin", []).append((T(19) - T(18)).nanmedian().item())
    res.setdefault("end_max", []).append(T(19).nan_to_num(-1).max().item())
    res.setdefault("tail_to_end", []).append(T(19).nan_to_num(-1).max().item() - lemax.max().item())
    ci_ = idx // C
    sp, ra, da = [], [], []
    for c in ci_.unique():
        m = ci_ == c
        sp.append((lemax[m].max() - lemax[m].min()).item())
        ra.append((rx[m] - pumax[m].max()).nanmedian().item())
        da.append((dn[m] - rx[m]).nanmedian().item())
    res["le_spread_cl"].append(statistics.median(sp)); res["rx_after_clpush"].append(statistics.median(ra)); res["done_after_rx"].append(statistics.median(da))
print(f"case {ci} ({case.get('batch')}x{case.get('q_len')}) CTAs={len(idx)} C={C}: medians over reps (us, global time from the first CTA start)")
for k, v in res.items():
    print(f"  {k:16s} {statistics.median(v):8.3f}   (min {min(v):.3f} max {max(v):.3f})")
