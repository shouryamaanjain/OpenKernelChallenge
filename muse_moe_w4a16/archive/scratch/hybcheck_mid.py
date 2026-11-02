import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w); torch.cuda.synchronize()
bad = 0; n = 0
for bs in (17, 19, 20, 24, 27, 28, 30, 31, 32, 1, 8, 16, 33, 64, 128, 256, 257, 384):
    for seed in (21, 22, 23, 24):
        for dist in ("normal", "skewed"):
            d = ref.generate_input(bs, 'ep8', seed=seed * 1000 + bs, dist=dist, device='cuda')
            out = sub.kernel_fn(d, st); torch.cuda.synchronize()
            ok, msg = ref.check_implementation(d, out, w)
            n += 1
            if not ok:
                bad += 1; print('FAIL', bs, seed, dist, msg, flush=True)
# repeated calls with fresh inputs inside one CUDA graph (state reuse across replays)
for bs in (24, 32):
    d0 = ref.generate_input(bs, 'ep8', seed=777, device='cuda')
    sx, sid, stw = d0["hidden_states"].clone(), d0["topk_ids"].clone(), d0["topk_weights"].clone()
    dd = {"hidden_states": sx, "topk_ids": sid, "topk_weights": stw, "config": d0["config"]}
    out = sub.kernel_fn(dd, st); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = sub.kernel_fn(dd, st)
    for r in range(20):
        d = ref.generate_input(bs, 'ep8', seed=900 + r, dist="skewed" if r % 3 == 0 else "normal", device='cuda')
        sx.copy_(d["hidden_states"]); sid.copy_(d["topk_ids"]); stw.copy_(d["topk_weights"])
        g.replay(); torch.cuda.synchronize()
        ok, msg = ref.check_implementation(d, out, w)
        n += 1
        if not ok:
            bad += 1; print('FAIL graph', bs, r, msg, flush=True)
print(f'{n - bad}/{n} pass', flush=True)
