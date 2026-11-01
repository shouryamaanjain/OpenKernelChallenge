# BALQ per-CTA timeline (stamps in gpart + 400000 floats, 16 u64 per CTA): bq_tl.py impl.py case [reps]
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py"); ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ci = int(sys.argv[2]); reps = int(sys.argv[3]) if len(sys.argv) > 3 else 15
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
c = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}; seed = c.pop("seed")
data = ref.generate_input(**c, seed=seed, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
m.kernel_fn(data); torch.cuda.synchronize()
gp = [v for k, v in m._bufs.items() if isinstance(k, tuple) and k[0] == c["batch"] and k[1] == 8][0][0]
S = gp[400000:400000 + 132 * 32].view(torch.int64).view(-1, 16)
acc = {k: [] for k in ("gathers", "switch", "loopend", "arrive")}
for r in range(reps):
    S.zero_(); flush.sum(); torch.cuda.synchronize()
    m.kernel_fn(data); torch.cuda.synchronize()
    T = S.cpu()
    meta = T[:, 8]
    work = (meta >> 50) & 1
    t0 = T[work == 1, 0].min().item()
    nt0 = (meta & 0xfffff); two = (nt0 > 0) & (work == 1)
    for name, col in (("gathers", 1), ("switch", 2), ("loopend", 3), ("arrive", 4)):
        v = T[:, col]
        acc[name].append(((v[(work == 1) & (v > 0)] - t0).double() / 1000).tolist())
    if r == 0:
        le = (T[:, 3] - t0).double() / 1000
        print("CTAs", int(work.sum()), "two-segment", int(two.sum()), "loop end one-seg p50/max", round(le[(work == 1) & ~two].median().item(), 2), round(le[(work == 1) & ~two].max().item(), 2),
              "two-seg p50/max", round(le[two].median().item(), 2) if two.any() else None, round(le[two].max().item(), 2) if two.any() else None)
for name, v in acc.items():
    if not v or not v[0]: continue
    def q(xs, f): xs = sorted(xs); return xs[min(len(xs) - 1, int(f * len(xs)))]
    row = [statistics.median(q(x, f) for x in v) for f in (0, 0.1, 0.5, 0.9, 1.0)]
    print(f"{name:8s} " + " ".join(f"{x:8.2f}" for x in row))
