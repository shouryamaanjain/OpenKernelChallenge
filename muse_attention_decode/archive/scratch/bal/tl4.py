# per-CTA timeline (start, gatherer end, WG0/WG1 loop end, merge end) in the L2 proxy: tl2.py impl.py dbg_offset_floats
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
case = {k: v for k, v in cases[9].items() if k not in ("load", "weight")}
seed = case.pop("seed")
data = ref.generate_input(**case, seed=seed, device="cuda")
pt = data["page_table"]; data["page_table"] = torch.where(pt >= 0, pt % 150000, pt)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for rep in range(4):
    flush.sum(); torch.cuda.synchronize(); impl.kernel_fn(data); torch.cuda.synchronize()
key = [k for k in impl._bufs if isinstance(k, tuple) and len(k) > 2 and k[0] == 16 and k[1] == 8][0]
gp = impl._bufs[key][0]
off = int(sys.argv[2])
n = 132
d = gp[off:].view(torch.int64)[:n * 8].view(n, 8).cpu()
t0 = d[:, 0][d[:, 0] > 0].min().item()
rows = [[(d[q, i].item() - t0) / 1e3 if d[q, i].item() > 0 else None for i in range(5)] + [d[q, 5].item() >> 32, d[q, 5].item() & 0xffffffff] for q in range(n) if d[q, 0] > 0]
for name, i in (("start", 0), ("gather end", 1), ("WG0 loop end", 2), ("WG1 loop end", 3), ("merge end", 4)):
    v = sorted(r[i] for r in rows if r[i] is not None)
    if v: print(f"{name:13s} n={len(v):3d} min {v[0]:7.2f} p10 {v[len(v)//10]:7.2f} p50 {v[len(v)//2]:7.2f} p90 {v[9*len(v)//10]:7.2f} max {v[-1]:7.2f}")

if len(rows[0]) > 5:
    sw = [r for r in rows if r[6] > 0]
    ns = [r for r in rows if r[6] == 0 and r[5] > 100]
    print("switch CTAs WG0 end:", " ".join(f"{r[5]}+{r[6]}:{r[2]:.1f}" for r in sw))
    v = sorted(r[2] for r in ns); print(f"single-seg WG0 end p50 {v[len(v)//2]:.2f} max {v[-1]:.2f} tiles {ns[0][5]}")

fin = [((d[q, 6].item() - t0) / 1e3) for q in range(n) if d[q, 6].item() > 0]
if fin: print("finalize end: n", len(fin), "max %.2f" % max(fin), "min %.2f" % min(fin))
