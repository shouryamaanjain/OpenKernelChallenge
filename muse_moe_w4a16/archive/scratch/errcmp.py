import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
mods = []
for p in sys.argv[1:]:
    spec = importlib.util.spec_from_file_location('m%d' % len(mods), p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    mods.append((p.split('/')[-1], m, m.prepare(w)))
for bs in (32, 128, 256):
    for dist in ("normal", "skewed"):
        d = ref.generate_input(bs, 'ep8', seed=4242 + bs, dist=dist, device='cuda')
        r = ref.ref_kernel(d, w).float()
        line = f"bs {bs:3d} {dist:6s}:"
        for name, m, st in mods:
            o = m.kernel_fn(d, st).float(); torch.cuda.synchronize()
            err = ((o - r).norm() / r.norm()).item()
            rows = ((o - r).norm(dim=1) / r.norm(dim=1).clamp(min=1e-12)).max().item()
            line += f" | {name} rel {err:.2e} worst-row {rows:.2e}"
        print(line, flush=True)
