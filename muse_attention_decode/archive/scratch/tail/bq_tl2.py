# per-CTA detail for two-segment BALQ CTAs: tiles per segment, switch, loop end, ms per tile per segment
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
rows = []
for r in range(7):
    S.zero_(); flush.sum(); torch.cuda.synchronize()
    m.kernel_fn(data); torch.cuda.synchronize()
    T = S.cpu(); meta = T[:, 8]; work = (meta >> 50) & 1
    t0 = T[work == 1, 0].min().item()
    rows.append([((T[i, 1] - t0) / 1000, (T[i, 2] - t0) / 1000 if T[i, 2] > 0 else 0, (T[i, 3] - t0) / 1000, int(meta[i] & 0xfffff), int((meta[i] >> 20) & 0xfffff)) for i in range(T.shape[0])])
med = lambda xs: statistics.median(xs)
print(" cta  nt0  nt1   gath  switch loopend  usA/tile usP/tile")
for i in range(132):
    g = med([rr[i][0] for rr in rows]); sw = med([rr[i][1] for rr in rows]); le = med([rr[i][2] for rr in rows]); nt0, nt1 = rows[0][i][3], rows[0][i][4]
    if nt0 > 0 or i % 11 == 0:
        ua = (sw - g) / max(1, nt0) if nt0 else 0; up = (le - (sw if nt0 else g)) / max(1, nt1)
        print(f"{i:4d} {nt0:4d} {nt1:4d} {g:6.2f} {sw:7.2f} {le:7.2f}  {ua:7.3f} {up:7.3f}")
