import os, sys, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v25.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
ext = sub._get_ext()
W = ref.generate_weights(ref.WEIGHTS_SEED)
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
for layer, m, cfg in [("o", 32, (64, 136, 1, 8)), ("o", 32, (64, 136, 2, 6)), ("unpooler", 32, (64, 136, 2, 6)), ("qkv_gate", 128, (128, 80, 4, 5)), ("o", 128, (128, 136, 1, 6)), ("o", 128, (128, 136, 2, 4))]:
    x = torch.randn((m, W[layer].shape[1]), device='cuda').to(torch.bfloat16)
    out = torch.empty((m, W[layer].shape[0]), dtype=torch.bfloat16, device='cuda')
    ext.dg_run(W[layer], x, out, *cfg, nodbg); torch.cuda.synchronize()
    ref_ = x.double() @ W[layer].double().t()
    print(layer, m, cfg, float((out.double() - ref_).norm() / ref_.norm()), flush=True)
