# SWQ vs base with random x restricted to one K rank's columns at a time (qkv CL=3: [0,2688) [2688,5440) [5440,8192))
import importlib.util, sys, ast, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
layer, m = sys.argv[2].split(':'); m = int(m)
a, b = ast.literal_eval(sys.argv[3]), ast.literal_eval(sys.argv[4])
M.CANDS = {(layer, m): [a, b]}
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
n, K = W[layer].shape
for lo_, hi_ in ((0, 2688), (2688, 5440), (5440, 8192)):
    x = torch.zeros(m, K, device='cuda')
    x[:, lo_:hi_] = torch.randn(m, hi_ - lo_, device='cuda')
    x = x.to(torch.bfloat16)
    oa = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); ob = torch.empty_like(oa)
    M._run(st, layer, a, x, oa); M._run(st, layer, b, x, ob); torch.cuda.synchronize()
    d = (oa.float() - ob.float()).abs()
    bad = (d > 1e-2 * oa.float().abs().clamp(min=1e-3)).nonzero()
    print(f"RANGE [{lo_},{hi_}): max diff {float(d.max()):.3e} bad {bad.shape[0]} rows", torch.unique(bad[:, 1]).tolist()[:24])
