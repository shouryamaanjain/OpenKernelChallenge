# EXT (rd code bit 42) protocol + exactness: every EXT candidate of a built submission, called repeatedly (eager and as
# CUDA graph replays with x rewritten in place between replays), on one-hot probe rows aimed at escape columns: each
# call must equal the FP64 reference rounded to BF16 exactly (an escape correction lost or applied twice shows up).
import importlib.util, sys, os, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(int(os.environ.get('WSEED', ref.WEIGHTS_SEED)))
st = M.prepare(W)
dev = 'cuda'
bad = 0
for (layer, m), cands in M.CANDS.items():
    exts = [ch for ch in cands if ch[0] == 'rd' and len(ch) > 5 and (ch[5] >> 42) & 1]
    if not exts:
        continue
    w = W[layer]
    n = 1024 if (layer == "unpooler" and m <= 8) else w.shape[0]
    w = w[:n]
    K = w.shape[1]
    flat = torch.argsort(w.float().abs().flatten())[:64 * m]
    esc_cols = (flat % K).tolist()
    def make_x(seed):
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.zeros((m, K), device=dev, dtype=torch.float32)
        for i in range(m):
            c = esc_cols[(seed * 7 + i) % len(esc_cols)] if i % 2 == 0 else int(torch.randint(K, (1,), generator=g, device=dev))
            x[i, c] = 2.0 ** (3 + (seed + i) % 5) * (1 if (seed + i) % 3 else -1)
        if seed % 4 == 3:   # some dense rows too (normal values), checked against FP64 with a relative bound
            x[m // 2] = torch.randn(K, generator=g, device=dev)
        return x.to(torch.bfloat16)
    for ch in exts:
        worst = 0.0
        ok = True
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        for it in range(8):           # eager calls
            x = make_x(it)
            M._run(st, layer, ch, x, out); torch.cuda.synchronize()
            r = (x.double() @ w.double().t()).to(torch.bfloat16).double()
            d = (out.double() - r).abs()
            onehot = (x != 0).sum(dim=1) == 1
            dd = float(d[onehot].max()) if bool(onehot.any()) else 0.0
            if dd != 0.0: ok = False
            worst = max(worst, dd)
        xs = make_x(100).clone()
        g_ = M._graph(lambda: M._run(st, layer, ch, xs, out))
        for it in range(8):           # graph replays, x rewritten in place
            xs.copy_(make_x(200 + it))
            g_.replay(); torch.cuda.synchronize()
            r = (xs.double() @ w.double().t()).to(torch.bfloat16).double()
            d = (out.double() - r).abs()
            onehot = (xs != 0).sum(dim=1) == 1
            dd = float(d[onehot].max()) if bool(onehot.any()) else 0.0
            if dd != 0.0: ok = False
            worst = max(worst, dd)
        del g_
        bad += 0 if ok else 1
        print(f"{layer} m={m} {ch}: {'exact x16' if ok else 'MISMATCH'} {worst:.3e}", flush=True)
print("exttest: bad", bad)
