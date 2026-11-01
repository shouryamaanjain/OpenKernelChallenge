# per-SM loop-end comparison: bq_sm.py impl.py case -> per-SM loop end (median of reps), tiles, us/tile
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py"); ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ci = int(sys.argv[2])
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
c = {k: v for k, v in cases[ci].items() if k not in ("load", "weight")}; seed = c.pop("seed")
data = ref.generate_input(**c, seed=seed, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
m.kernel_fn(data); torch.cuda.synchronize()
gp = [v for k, v in m._bufs.items() if isinstance(k, tuple) and k[0] == c["batch"] and k[1] == 8][0][0]
S = gp[400000:400000 + 132 * 32].view(torch.int64).view(-1, 16)
per = {}
for r in range(9):
    S.zero_(); flush.sum(); torch.cuda.synchronize()
    m.kernel_fn(data); torch.cuda.synchronize()
    T = S.cpu(); meta = T[:, 8]; work = (meta >> 50) & 1
    t0 = T[work == 1, 0].min().item()
    for i in range(T.shape[0]):
        if not work[i]: continue
        sm = int(T[i, 9]); nt = int(meta[i] & 0xfffff) + int((meta[i] >> 20) & 0xfffff)
        per.setdefault(sm, []).append(((T[i, 3] - t0) / 1000, nt, int(meta[i] & 0xfffff) > 0))
out = []
for sm in sorted(per):
    v = per[sm]; le = statistics.median(x[0] for x in v); nt = v[0][1]; two = v[0][2]
    out.append((sm, le, nt, two))
print("sm loopend tiles us/tile two")
for sm, le, nt, two in out: print(f"{sm:3d} {le:7.2f} {nt:4d} {le / max(1, nt):6.3f} {int(two)}")
