# Run the attn8v timeline build on a benchmark case: python tl8v_run.py <tl.py> <case> <dbgf> [slot]
import sys, json, importlib.util, torch, statistics as st
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1])
impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci, dbgf = int(sys.argv[2]), int(sys.argv[3])
slot = int(sys.argv[4]) if len(sys.argv) > 4 else 0
impl.DBGF = dbgf
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
seed = case.pop("seed")
data = ref.generate_input(**case, seed=seed, device="cuda")
flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
impl.kernel_fn(data); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
with torch.cuda.graph(g):
    out = impl.kernel_fn(data)
ts = []
for r in range(30):
    flush.sum(); torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
    ts.append(e0.elapsed_time(e1) * 1000)
print(f"case {ci} dbgf {dbgf}: graph replay median {st.median(ts):.1f} us (min {min(ts):.1f})")
D = impl.DBG.view(8, 4, 256, 4).cpu()
t0 = int(D[slot, 0, 255, 0])
def rel(x): return (int(x) - t0) if int(x) else None
# number of tiles: last tile with a consumer stamp
nt = max([i for i in range(255) if int(D[slot, 2, i, 0]) or int(D[slot, 3, i, 0])] + [0]) + 1
print(f"slot {slot}: ntiles {nt}; role starts (clk from gatherer start):", [rel(D[slot, r, 255, 0]) for r in range(4)])
rows = []
for it in range(nt):
    c = 2 + (it & 1)
    g_ = [rel(D[slot, 0, it, e]) for e in range(4)]
    t_ = [rel(D[slot, 1, it, e]) for e in range(3)]
    c_ = [rel(D[slot, c, it, e]) for e in range(4)]
    rows.append((it, g_, t_, c_))
show = list(range(min(nt, 8))) + list(range(max(8, nt // 2 - 3), min(nt, nt // 2 + 3))) + list(range(max(8, nt - 4), nt))
seen = set()
print("tile | gath: landed  emptyok  vlfree   issued | trans: kfull  emptyok  done | cons: top  smaxdone  vtfull  wait0done")
for it, g_, t_, c_ in rows:
    if it in seen or it not in show: continue
    seen.add(it)
    f = lambda v: f"{v:8d}" if v is not None else "       -"
    print(f"{it:4d} |" + "".join(f(v) for v in g_) + " |" + "".join(f(v) for v in t_) + " |" + "".join(f(v) for v in c_))
# steady-state averages over the middle half
lo, hi = nt // 4, 3 * nt // 4
def avg(fn):
    v = [fn(r) for r in rows[lo:hi]]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else float("nan")
def d(a, b): return (b - a) if (a is not None and b is not None) else None
print(f"steady state (tiles {lo}..{hi}):")
print(f"  gatherer period/tile      {avg(lambda r: d(rows[r[0]-1][1][0], r[1][0]) if r[0] > 0 else None):8.0f} clk")
print(f"  gatherer wait empty       {avg(lambda r: d(r[1][0], r[1][1])):8.0f}   wait vlfree {avg(lambda r: d(r[1][1], r[1][2])):8.0f}   issue {avg(lambda r: d(r[1][2], r[1][3])):8.0f}")
print(f"  gatherer issued->next landed {avg(lambda r: d(r[1][3], rows[r[0]+1][1][0]) if r[0] + 1 < nt else None):8.0f}")
print(f"  transposer period/tile    {avg(lambda r: d(rows[r[0]-1][2][2], r[2][2]) if r[0] > 0 else None):8.0f}   kfull wait {avg(lambda r: d(rows[r[0]-1][2][2], r[2][0]) if r[0] > 0 else None):8.0f}   empty wait {avg(lambda r: d(r[2][0], r[2][1])):8.0f}   work {avg(lambda r: d(r[2][1], r[2][2])):8.0f}")
print(f"  consumer period/2 tiles   {avg(lambda r: d(rows[r[0]-2][3][0], r[3][0]) if r[0] > 1 else None):8.0f}")
print(f"  consumer softmax          {avg(lambda r: d(r[3][0], r[3][1])):8.0f}   vtfull wait {avg(lambda r: d(r[3][1], r[3][2])):8.0f}   pv+qk+wait0 {avg(lambda r: d(r[3][2], r[3][3])):8.0f}   wait0->top {avg(lambda r: d(r[3][3], rows[r[0]+2][3][0]) if r[0] + 2 < nt else None):8.0f}")
print(f"  vtfull ready (trans done) -> consumer passes vtfull: {avg(lambda r: d(r[2][2], r[3][2])):8.0f}")
