import os, sys, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v34.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
ext = sub._get_ext()
W = ref.generate_weights(ref.WEIGHTS_SEED)
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
layer, m, cfg = sys.argv[1], int(sys.argv[2]), tuple(int(v) for v in sys.argv[3].split('-'))
w = W[layer].contiguous(); x = torch.randn((m, w.shape[1]), device='cuda').to(torch.bfloat16)
o = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device='cuda')
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
for i in range(3):
    FL.sum(); ext.dg_run(w, x, o, *cfg, nodbg)
torch.cuda.synchronize()
