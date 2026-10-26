import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][int(sys.argv[2])].items() if k not in ("load", "weight")}
seed = case.pop("seed")
data = ref.generate_input(**case, seed=seed, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
impl.kernel_fn(data); torch.cuda.synchronize()
for r in range(3):
    flush.sum(); impl.PH.zero_(); torch.cuda.synchronize(); impl.kernel_fn(data); torch.cuda.synchronize()
P = impl.PH.view(-1, 16).cpu()
P = P[P[:, 0] > 0].double()
t0 = P[:, 0].min()
def q(col, name):
    v = P[:, col]; v = v[v > 0]
    v = ((v - t0) / 1000.0).sort().values
    n = v.numel()
    if n == 0: return
    print(f"  {name:14s} min {v[0]:7.2f}  p50 {v[n // 2]:7.2f}  max {v[-1]:7.2f}  (n={n})")
print(f"CTAs {P.shape[0]}; ntiles min/mean/max {P[:,7].min():.0f}/{P[:,7].mean():.0f}/{P[:,7].max():.0f}; us from first CTA start:")
q(0, "start"); q(1, "gather loop"); q(2, "cons loop"); q(3, "cons end"); q(4, "rx landed"); q(5, "cluster merged"); q(6, "final merge")
v = P[:, 3] - P[:, 2]; print(f"  consumer loop duration per CTA: min {v.min()/1000:.2f} max {v.max()/1000:.2f} us; per tile {(v / P[:, 7].clamp(min=1)).median()/1000*1780:.0f} clk (median)")
mx = P[:, 7].max()
full = P[P[:, 7] == mx]
v = (full[:, 3] - t0) / 1000.0
d = (full[:, 3] - full[:, 2]) / 1000.0
print(f"  full CTAs ({full.shape[0]}, {mx:.0f} tiles): loop end min {v.min():.2f} p50 {v.median():.2f} max {v.max():.2f}; loop duration min {d.min():.2f} max {d.max():.2f}; loop start spread {(full[:,2].max()-full[:,2].min())/1000:.2f}")
fm = P[P[:, 6] > 0]
dd = (fm[:, 6] - fm[:, 5]) / 1000.0
d2 = (fm[:, 5] - fm[:, 4]) / 1000.0
d3 = (fm[:, 4] - fm[:, 3]) / 1000.0
print(f"  final-merge CTAs: final merge duration min {dd.min():.2f} p50 {dd.median():.2f} max {dd.max():.2f} us; cluster merge {d2.median():.2f}; push->rx landed {d3.median():.2f}")
allc = P[P[:, 4] > 0]
print(f"  all CTAs: cons end -> rx landed p50 {((allc[:,4]-allc[:,3])/1000).median():.2f} max {((allc[:,4]-allc[:,3])/1000).max():.2f}; rx landed -> cluster merged p50 {((allc[:,5]-allc[:,4])/1000).median():.2f}")

fm = P[P[:, 6] > 0]
def dt(a, b): return ((fm[:, b] - fm[:, a]) / 1000.0).median().item()
print(f"  final merge steps (us, median over merging CTAs): sync {dt(5, 8):.2f}, atomic {dt(8, 9):.2f}, bcast {dt(9, 10):.2f}, loads+merge(pass 0) {dt(10, 11):.2f}, finalize(pass 0) {dt(11, 12):.2f}, rest {dt(12, 6):.2f}")
