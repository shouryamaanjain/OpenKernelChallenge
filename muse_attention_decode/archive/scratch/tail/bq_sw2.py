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
rows = {}
for r in range(7):
    S.zero_(); flush.sum(); torch.cuda.synchronize(); m.kernel_fn(data); torch.cuda.synchronize()
    T = S.cpu().tolist()
    for i, t in enumerate(T):
        if t[2] == 0: continue
        e0 = min(t[5:9]); e1 = max(t[5:9]); r0 = min(t[10:14]); r1 = max(t[10:14])
        rows.setdefault(i, []).append(((t[14] - e0) / 1000, (t[15] - e0) / 1000, (r0 - e0) / 1000, (e1 - e0) / 1000, (r1 - e0) / 1000))
print("cta  gatherA_last  gatherP_first  firstPready  lastEndA  lastPready   (us after the first WG's end of A)")
for i in sorted(rows):
    v = rows[i]; med = lambda k: statistics.median(x[k] for x in v)
    print(f"{i:4d} {med(0):9.2f} {med(1):12.2f} {med(2):11.2f} {med(3):9.2f} {med(4):10.2f}")
