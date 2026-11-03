# run one mq pooler-shaped candidate at 32 CTAs a few times (for ncu)
import importlib.util, sys, ast, math, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
cand = ast.literal_eval(sys.argv[2]); N = int(sys.argv[3]); layer, K, m = 'pooler', 8192, 32
W = ref.generate_weights(ref.WEIGHTS_SEED)
gen = torch.Generator(device='cuda').manual_seed(5151)
W[layer] = (torch.randn((N, K), generator=gen, device='cuda') / math.sqrt(K)).to(torch.bfloat16)
M.LAYER_NAMES = [layer]; M.CANDS = {(layer, m): [cand]}
st = M.prepare(W)
x = torch.randn(m, K, device='cuda').to(torch.bfloat16); out = torch.empty(m, N, device='cuda', dtype=torch.bfloat16)
fl = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
for i in range(3):
    fl.sum(); M._run(st, layer, cand, x, out)
torch.cuda.synchronize(); print('done')
