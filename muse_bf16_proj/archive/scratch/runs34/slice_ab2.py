# unpooler slice m=1 / m=8: paired cold-L2 graph A/B of the cluster pick vs the cluster-free (1,2,32,1) route (GPU lock)
import importlib.util, sys, fcntl, torch, statistics as S
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
C = [('rd', 1, 2, 8, 4, 13511073772601445), ('rd', 1, 2, 32, 1, 274890489957), ('rd', 1, 2, 32, 1, 13511073772601445)]
M.LAYER_NAMES = ['unpooler']
M.CANDS = {('unpooler', 1): C, ('unpooler', 8): C}
with open('/work/.gpu.lock', 'w') as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    st = M.prepare(W)
    for m in (1, 8):
        x = ref.generate_input(m, 'unpooler', seed=3)['x']
        outs = [torch.empty(m, 1024, device='cuda', dtype=torch.bfloat16) for _ in C]
        gs = [M._graph(lambda c=c, o=o: M._run(st, 'unpooler', c, x, o)) for c, o in zip(C, outs)]
        res = [[] for _ in C]
        for rnd in range(5):
            ts = M._time(gs, reps=401)
            for i, t in enumerate(ts): res[i].append(t * 1e3)
        print(f"m={m}: " + " | ".join(f"{c[1:5]},{c[5] % 1000000} med {S.median(r):.3f} (min {min(r):.3f})" for c, r in zip(C, res)), flush=True)
