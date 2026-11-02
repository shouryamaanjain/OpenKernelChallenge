"""Correctness of a submission on held-out weights: another seed, and wide (log-uniform 2^-6..448) block scales."""
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
import nvfp4
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)

def wide_weights(seed, device='cuda'):
    gen = torch.Generator(device=device).manual_seed(seed)
    D, I, N = 4096, 4096, 256
    w13, w13_sf, gs13 = nvfp4.random_weights(2 * I, D, generator=gen, device=device, leading=(N,), wide_scales=True)
    w2, w2_sf, gs2 = nvfp4.random_weights(D, I, generator=gen, device=device, leading=(N,), wide_scales=True)
    return {"w13": w13, "w13_sf": w13_sf, "w13_gs": gs13.expand(N).contiguous(), "w2": w2, "w2_sf": w2_sf,
            "w2_gs": gs2.expand(N).contiguous(),
            "post_norm_w": (0.1 * torch.randn((D,), generator=gen, device=device)).to(torch.bfloat16)}

for tag, w in (("seed1", ref.generate_weights(1, device='cuda')), ("wide777", wide_weights(777))):
    st = sub.prepare(w); torch.cuda.synchronize()
    bad = n = 0; worst = 0.0
    for bs in (1, 4, 8, 16, 32, 33, 128, 256):
        for seed in (5, 6):
            for dist in ("normal", "skewed"):
                d = ref.generate_input(bs, 'ep8', seed=seed * 100 + bs, dist=dist, device='cuda')
                out = sub.kernel_fn(d, st); torch.cuda.synchronize()
                ok, msg = ref.check_implementation(d, out, w)
                n += 1
                if not ok:
                    bad += 1; print(tag, 'FAIL', bs, seed, dist, msg, flush=True)
    print(f"{tag}: {n - bad}/{n} pass", flush=True)
    del st; torch.cuda.empty_cache()
