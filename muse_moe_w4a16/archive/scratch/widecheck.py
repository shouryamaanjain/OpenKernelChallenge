"""Correctness of a submission on weights with wide block scales (nvfp4.random_weights(wide_scales=True)), several bs."""
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
import nvfp4
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
gen = torch.Generator(device='cuda').manual_seed(4242)
N, DE, DH = ref.N_EXPERTS, ref.D_EXPERT, ref.D_HIDDEN
w13, w13_sf, gs13 = nvfp4.random_weights(2 * DE, DH, generator=gen, device='cuda', leading=(N,), wide_scales=True)
w2, w2_sf, gs2 = nvfp4.random_weights(DH, DE, generator=gen, device='cuda', leading=(N,), wide_scales=True)
w = {"w13": w13, "w13_sf": w13_sf, "w13_gs": gs13.expand(N).contiguous(), "w2": w2, "w2_sf": w2_sf,
     "w2_gs": gs2.expand(N).contiguous(),
     "post_norm_w": (0.1 * torch.randn((DH,), generator=gen, device='cuda')).to(torch.bfloat16)}
st = sub.prepare(w); torch.cuda.synchronize()
bad = n = 0
for bs in (1, 4, 8, 16, 32, 33, 64, 128, 256):
    for seed in (1, 2):
        for dist in ("normal", "skewed"):
            d = ref.generate_input(bs, 'ep8', seed=seed * 1000 + bs, dist=dist, device='cuda')
            out = sub.kernel_fn(d, st); torch.cuda.synchronize()
            ok, msg = ref.check_implementation(d, out, w)
            n += 1
            if not ok:
                bad += 1; print('FAIL', bs, seed, dist, msg)
print(f'{n - bad}/{n} pass (wide scales)')
