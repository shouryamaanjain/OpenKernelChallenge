# H100 cost split of EXT candidates: times each EXT candidate, its no-wait / no-escape-work debug twins and the
# escape-free base (inexact debug variants are timed directly, not through the tuner's exactness gate).
import importlib.util, sys, os, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
for (layer, m), cands in M.CANDS.items():
    exts = [ch for ch in cands if ch[0] == 'rd' and len(ch) > 5 and (ch[5] >> 42) & 1 and not (ch[5] >> 43) & 3]
    for ch in exts:
        base = ('rd',) + ch[1:5] + (ch[5] & ~(1 << 42),)
        nw = ('rd',) + ch[1:5] + (ch[5] | (1 << 43),)
        ne_ = ('rd',) + ch[1:5] + (ch[5] | (1 << 44),)
        pick = st["choice"].get((layer, m))
        N, K = W[layer].shape
        n = 1024 if (layer == "unpooler" and m <= 8) else N
        x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
        chs = [pick, base, ch, nw, ne_]
        outs = [torch.empty(m, n, device='cuda', dtype=torch.bfloat16) for _ in chs]
        gs = [M._graph(lambda c=c, o=o: M._run(st, layer, c, x, o)) for c, o in zip(chs, outs)]
        ts = M._time(gs, reps=201)
        print(f"{layer} m={m}: pick {ts[0]*1e3:.2f} | esc-free {ts[1]*1e3:.2f} | EXT {ts[2]*1e3:.2f} | EXT no-wait {ts[3]*1e3:.2f} | EXT no-esc-work {ts[4]*1e3:.2f}   ({ch[5]})", flush=True)
        del gs
