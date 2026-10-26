# python tl8v3_run.py <tl.py> <case> <dbgf> [slot]: fine consumer timeline (events per make_tl8v3)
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
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    impl.kernel_fn(data)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    out = impl.kernel_fn(data)
ts = []
for r in range(30):
    flush.sum(); torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
    ts.append(e0.elapsed_time(e1) * 1000)
print(f"{sys.argv[1].split('/')[-1]} case {ci} dbgf {dbgf}: graph replay median {st.median(ts):.1f} us")
D = impl.DBG.view(8, 4, 256, 8).cpu().tolist()
t0 = D[slot][0][255][0]
nt = max([i for i in range(255) if D[slot][2][i][0] or D[slot][3][i][0]] + [0]) + 1
lo, hi = nt // 4, 3 * nt // 4
def c(it, e):
    v = D[slot][2 + (it & 1)][it][e]
    return v - t0 if v else None
names = ["top", "QKwait", "ppwait", "exps", "PVwait", "QKiss", "vtfull", "end"]
print("tile " + " ".join(f"{n:>7s}" for n in names))
for it in list(range(lo, lo + 6)):
    print(f"{it:4d} " + " ".join(f"{c(it, e):7d}" if c(it, e) is not None else "      -" for e in range(8)))
seg = {}
for it in range(lo, hi):
    for e in range(1, 8):
        a, b_ = c(it, e - 1), c(it, e)
        if a is not None and b_ is not None:
            seg.setdefault(e, []).append(b_ - a)
    if it + 2 < nt and c(it + 2, 0) is not None and c(it, 7) is not None:
        seg.setdefault(8, []).append(c(it + 2, 0) - c(it, 7))
    if it >= 2 and c(it, 0) is not None and c(it - 2, 0) is not None:
        seg.setdefault(9, []).append(c(it, 0) - c(it - 2, 0))
lab = {1: "top->QK done", 2: "->pp turn", 3: "->exps issued", 4: "->PV(it-2) done", 5: "->QK(it+2) issued", 6: "->vtfull ok", 7: "->PV issued", 8: "end->next top", 9: "period/2 tiles"}
print("  ".join(f"{lab[k]} {sum(v)/len(v):.0f}" for k, v in sorted(seg.items())))
