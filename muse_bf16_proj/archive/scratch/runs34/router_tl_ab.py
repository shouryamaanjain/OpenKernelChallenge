# router m=128 / 256: cold-L2 graph-replay A/B of the base picks vs the rtzy TL (TMA loads) twins (takes the GPU lock)
import importlib.util, sys, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
SETS = {128: [('rtz', 1, 8, 8, 1, 3, 1, 0, 129), ('rtzy', 1, 8, 8, 1, 3, 1, 0, 4737)],
        256: [('rtzy', 2, 8, 7, 2, 3, 1, 0, 641), ('rtzy', 2, 8, 7, 2, 3, 1, 0, 4737), ('rtzy', 2, 8, 6, 2, 3, 1, 0, 4737)]}
M.LAYER_NAMES = []
M.CANDS = {('router', m): c for m, c in SETS.items()}
with open('/work/.gpu.lock', 'w') as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    st = M.prepare(W)
    for m, cs in SETS.items():
        x = ref.generate_input(m, 'router', seed=3)['x']
        outs = [torch.empty(m, 256, device='cuda') for _ in cs]
        gs = [M._graph(lambda c=c, o=o: M._run(st, 'router', c, x, o)) for c, o in zip(cs, outs)]
        for rnd in range(3):
            ts = M._time(gs, reps=301)
            print(f"m={m} round {rnd}: " + " | ".join(f"{c} {t * 1e3:.2f}" for c, t in zip(cs, ts)), flush=True)
