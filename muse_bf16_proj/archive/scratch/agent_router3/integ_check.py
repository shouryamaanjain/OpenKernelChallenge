# agent_router3: integration check of a built submission: prepare() once (tuner lines), exactness of every router
# candidate on probe rows aimed at the smallest |w| columns (as scratch/pp/candcheck.py), kernel_fn at off-bucket m with
# the judge's checker (as scratch/pp/nearcheck.py), and the 9 judge test cases. Wrap in flock for the tuner timing.
import sys, importlib.util, time, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
t0 = time.time()
st = M.prepare(W)
print(f"prepare {time.time() - t0:.0f}s; router choices:", {k: v for k, v in st["choice"].items() if k[0] == "router"}, flush=True)
dev, bad = 'cuda', 0
w = W["router"]
for (layer, m), cands in M.CANDS.items():
    if layer != "router" or m < 128:
        continue
    flat = torch.argsort(w.abs().flatten())[:4 * m]
    cols = (flat % 8192).tolist()
    g = torch.Generator(device=dev).manual_seed(7)
    x = torch.zeros((m, 8192), device=dev)
    for i in range(m):
        c = cols[i] if i % 2 == 0 else int(torch.randint(8192, (1,), generator=g, device=dev))
        x[i, c] = 2.0 ** (3 + i % 5) * (1 if i % 3 else -1)
    x = x.to(torch.bfloat16)
    r = x.double() @ w.double().t()
    for ch in cands:
        out = torch.empty((m, 256), dtype=torch.float32, device=dev)
        M._run(st, layer, ch, x, out); torch.cuda.synchronize()
        d = float(((out.double() - r).norm(dim=-1) / r.norm(dim=-1).clamp(min=1e-30)).max())
        ok = d < 1e-3
        bad += not ok
        print(f"cand router m={m} {ch}: {'exact' if ok else 'MISMATCH'} {d:.2e}", flush=True)
for m in (33, 64, 100, 127, 128, 129, 200, 255, 256):
    for dist in ('normal', 'outliers'):
        data = ref.generate_input(m, "router", seed=1000 + m, dist=dist)
        out = M.kernel_fn(data, st); torch.cuda.synchronize()
        ok, msg = ref.check_implementation(data, out, W)
        bad += not ok
        print(f"near router m={m} {dist}: {'PASS' if ok else 'FAIL'} {msg}", flush=True)
for m, layer, dist in [(1, "qkv_gate", "normal"), (7, "pooler", "normal"), (33, "o", "normal"), (130, "unpooler", "normal"), (5, "unpooler", "normal"),
                       (8, "router", "normal"), (9, "router", "outliers"), (512, "qkv_gate", "outliers"), (1000, "unpooler", "outliers")]:
    data = ref.generate_input(m, layer, seed=77, dist=dist)
    out = M.kernel_fn(data, st); torch.cuda.synchronize()
    ok, msg = ref.check_implementation(data, out, W)
    bad += not ok
    print(f"test m={m} {layer} {dist}: {'PASS' if ok else 'FAIL'} {msg[:90]}", flush=True)
print("integ_check bad", bad)
