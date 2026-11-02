# MX state locality: two prepared weight sets in one process; each state's MX candidates must use their own weights.
import importlib.util, sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
M.LAYER_NAMES = ['qkv_gate']
M.CANDS = {k: [c for c in v if c[0] == 'rd' and len(c) > 5 and (c[5] >> 58) & 1][:3] for k, v in M.CANDS.items() if k in (('qkv_gate', 1), ('qkv_gate', 8))}
WA, WB = ref.generate_weights(ref.WEIGHTS_SEED), ref.generate_weights(4242)
sA = M.prepare(WA); sB = M.prepare(WB)
bad = 0
for (lay, m), cands in M.CANDS.items():
    x = torch.randn((m, 8192), device='cuda').to(torch.bfloat16)
    for ch in cands:
        for nm, st, W in (('A', sA, WA), ('B', sB, WB), ('A again', sA, WA)):
            out = torch.empty((m, 2304), dtype=torch.bfloat16, device='cuda')
            M._run(st, 'qkv_gate', ch, x, out); torch.cuda.synchronize()
            r = (x.double() @ W['qkv_gate'].double().t())
            e = float((out.double() - r).abs().max() / r.abs().max())
            ok = e < 1e-2
            bad += not ok
            print(f"m={m} {ch[5]} state {nm}: rel err {e:.1e} {'ok' if ok else 'WRONG'}", flush=True)
print("twostate bad", bad)
