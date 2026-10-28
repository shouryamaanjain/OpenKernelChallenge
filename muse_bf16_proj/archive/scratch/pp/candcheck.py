# Exactness of every candidate of a built submission / sweep module on probe rows aimed at escape columns.
# usage (in the container): python scratch/pp/candcheck.py <module.py>   (runs the module's prepare(), then all CANDS)
import importlib.util, sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
import os
W = ref.generate_weights(int(os.environ.get('WSEED', ref.WEIGHTS_SEED)))
st = M.prepare(W)
dev = 'cuda'
bad = 0
only = os.environ.get('ONLY')
for (layer, m), cands in M.CANDS.items():
    if only and layer not in only.split(','): continue
    w = W[layer]
    n = 1024 if (layer == "unpooler" and m <= 8) else w.shape[0]
    w = w[:n]
    K = w.shape[1]
    # columns holding the smallest |w| (where the 12-bit escapes live) + random columns
    a = w.float().abs() if layer != "router" else w.abs()
    flat = torch.argsort(a.flatten())[:4 * m]
    cols = (flat % K).tolist()
    g = torch.Generator(device=dev).manual_seed(7)
    x = torch.zeros((m, K), device=dev, dtype=torch.float32)
    for i in range(m):
        c = cols[i] if i % 2 == 0 else int(torch.randint(K, (1,), generator=g, device=dev))
        x[i, c] = 2.0 ** (3 + i % 5) * (1 if i % 3 else -1)
    x = x.to(torch.bfloat16)
    r = (x.double() @ w.double().t())
    odt = torch.float32 if layer == "router" else torch.bfloat16
    for ch in cands:
        out = torch.empty((m, n), dtype=odt, device=dev)
        try:
            M._run(st, layer, ch, x, out); torch.cuda.synchronize()
        except Exception as e:
            print(f"{layer} m={m} {ch}: FAILED {str(e)[:100]}"); bad += 1; continue
        if layer == "router":
            d = float(((out.double() - r).norm(dim=-1) / r.norm(dim=-1).clamp(min=1e-30)).max())
            okk = d < 1e-3
        else:
            d = float((out.double() - r.to(torch.bfloat16).double()).abs().max())
            okk = d == 0.0
        if not okk: bad += 1
        print(f"{layer} m={m} {ch}: {'exact' if okk else 'MISMATCH'} {d:.3e}", flush=True)
print("candcheck: bad", bad)
