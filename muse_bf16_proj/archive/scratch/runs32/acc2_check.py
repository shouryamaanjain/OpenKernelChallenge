# base vs ACC2 twin, element-wise, against an FP64 reference (unpooler slice m = 1..8 and a few other buckets)
import importlib.util, sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', 'scratch/runs32/exp23.py'); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
PAIRS = [("unpooler", 8, ('rd', 1, 2, 8, 4, 274890489957), ('rd', 1, 2, 8, 4, 2305843284104183909)),
         ("pooler", 8, ('rd', 1, 1, 16, 1, 9007474174593253), ('rd', 1, 1, 16, 1, 2314850483388287205)),
         ("qkv_gate", 1, ('rd', 1, 1, 16, 1, 292733975821025893), ('rd', 1, 1, 16, 1, 2598576985034719845))]
M.CANDS = {(l, b): [c0, c1] for l, b, c0, c1 in PAIRS}
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
for layer, b, c0, c1 in PAIRS:
    N, K = W[layer].shape
    for m in sorted({1, 5, b}):
        if m > b: continue
        n = 1024 if (layer == 'unpooler' and m <= 8) else N
        torch.manual_seed(7 + m)
        x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
        r64 = x.double() @ W[layer][:n].double().t()
        outs = []
        for c in (c0, c1):
            o = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)
            M._run(st, layer, c, x, o); torch.cuda.synchronize(); outs.append(o)
        e = [((o.double() - r64).norm() / r64.norm()).item() for o in outs]
        diff = (outs[0] != outs[1]).sum().item()
        rb = r64.to(torch.bfloat16)
        eqref = [(o == rb).float().mean().item() for o in outs]
        print(f"{layer} m={m}: base err {e[0]:.3e} acc2 err {e[1]:.3e} | elements differing {diff}/{outs[0].numel()} | bf16(ref) equality base {eqref[0]:.4f} acc2 {eqref[1]:.4f}", flush=True)
