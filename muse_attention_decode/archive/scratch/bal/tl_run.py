import sys, importlib.util, torch, json
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
ci = int(sys.argv[2])
case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}
data = ref.generate_input(**case, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for rep in range(3):
    flush.sum(); torch.cuda.synchronize()
    out = impl.kernel_fn(data); torch.cuda.synchronize()
key = [k for k in impl._bufs if isinstance(k, tuple) and k[0] == case["batch"] and k[1] == 8][0]
gp = impl._bufs[key][0]
B = case["batch"]
d = gp[B * 128 * 68:].view(torch.int64)[:132 * 8].view(132, 8).cpu()
t0 = d[:, 0][d[:, 0] > 0].min().item()
rows = []
for q in range(132):
    if d[q, 0] == 0: continue
    st = (d[q, 0].item() - t0) / 1e3; ge = (d[q, 1].item() - t0) / 1e3; c0 = (d[q, 2].item() - t0) / 1e3; c1 = (d[q, 3].item() - t0) / 1e3; me = (d[q, 4].item() - t0) / 1e3 if d[q, 4] > 0 else -1; gb = (d[q, 5].item() - t0) / 1e3 if d[q, 5] > 0 else -1
    nta, ntb = d[q, 6].item() >> 32, d[q, 6].item() & 0xffffffff
    rows.append((q, st, ge, c0, c1, me, gb, nta, ntb, d[q, 7].item() >> 32, (d[q, 7].item() & 0xffffffff) - 1))
import statistics
for name, idx in (("start", 1), ("gather end", 2), ("WG0 loop end", 3), ("WG1 loop end", 4)):
    v = sorted(r[idx] for r in rows)
    print(f"{name:14s} min {v[0]:7.2f} p10 {v[len(v)//10]:7.2f} p50 {v[len(v)//2]:7.2f} p90 {v[9*len(v)//10]:7.2f} max {v[-1]:7.2f}")
for r in sorted(rows, key=lambda r: -r[5])[:6]: print("slowest", r)
for r in sorted(rows, key=lambda r: r[5])[:4]: print("fastest", r)
