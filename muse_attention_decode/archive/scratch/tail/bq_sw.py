# switch cost for two-segment BALQ CTAs: per-WG end of A (STP[5+w]), P first tile ready (STP[10+w]), WG0 P first QK done (STP[4])
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py"); ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
c = {k: v for k, v in cases[9].items() if k not in ("load", "weight")}; seed = c.pop("seed")
data = ref.generate_input(**c, seed=seed, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
m.kernel_fn(data); torch.cuda.synchronize()
gp = [v for k, v in m._bufs.items() if isinstance(k, tuple) and k[0] == 16 and k[1] == 8][0][0]
S = gp[400000:400000 + 132 * 32].view(torch.int64).view(-1, 16)
acc = []
for r in range(7):
    S.zero_(); flush.sum(); torch.cuda.synchronize(); m.kernel_fn(data); torch.cuda.synchronize()
    T = S.cpu().double().tolist()
    for i in range(len(T)):
        if T[i][2] == 0: continue
        endA = [T[i][5 + w] for w in range(4)]; rdy = [T[i][10 + w] for w in range(4)]
        acc.append((i, max(endA) - min(endA), statistics.mean([(rdy[w] - endA[w]) for w in range(4)]), max(rdy) - min(endA), T[i][3] - max(rdy)))
by = {}
for a in acc: by.setdefault(a[0], []).append(a[1:])
print("cta  endA-spread  mean(endA->Pready)  firstEndA->lastPready  P-loop (us)")
for i in sorted(by):
    v = by[i]; med = lambda k: statistics.median(x[k] for x in v) / 1000
    print(f"{i:4d} {med(0):8.2f} {med(1):10.2f} {med(2):8.2f} {med(3):8.2f}")
