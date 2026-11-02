import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
mods = []
for p in sys.argv[1:]:
    spec = importlib.util.spec_from_file_location('m%d' % len(mods), p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    mods.append((p.split('/')[-1], m, m.prepare(w)))
same = 0; n = 0
for seed in range(40):
    d = ref.generate_input(1, 'ep8', seed=1234 + seed, device='cuda')
    outs = [m.kernel_fn(d, st) for _, m, st in mods]; torch.cuda.synchronize()
    n += 1
    same += int(all(torch.equal(outs[0], o) for o in outs[1:]))
print(f"bitwise identical bs1 outputs: {same}/{n}")
