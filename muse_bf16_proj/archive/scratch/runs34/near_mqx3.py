# og CH2 (o m=128 bucket twin) at nearby token counts m < 128 (partial x box): FP64 check + a probe row (GPU lock)
import importlib.util, sys, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
C = [('mq', 4, 1, 4, 2, 4, 1, 132352), ('mq', 4, 1, 4, 2, 4, 1, 66816)]
M.LAYER_NAMES = ['o']
M.CANDS = {('o', 32): C}
with open('/work/.gpu.lock', 'w') as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    st = M.prepare(W)
    for c in C:
      for m in (17, 24, 31, 32):
        for rep in range(2):
          x = torch.randn(m, 1024, device='cuda').to(torch.bfloat16)
          x[3] = 0; x[3, 500] = -32.0
          out = torch.empty(m, 8192, device='cuda', dtype=torch.bfloat16)
          M._run(st, 'o', c, x, out); torch.cuda.synchronize()
          r = x.double() @ W['o'].double().t()
          e = float((out.double() - r).norm() / r.norm()); pr = float((out[3].double() - r[3]).abs().max())
          print(('OK ' if e < 1e-2 and pr == 0 else 'BAD'), c, f"m={m} rep {rep} err {e:.2e} probe {pr:.1e}", flush=True)
