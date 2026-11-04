# compile the patched decode-layer PX module (private name) and check dg code 1107 (RS) vs 107 vs FP64 at qkv m=128
import importlib.util, sys, torch, fcntl
spec = importlib.util.spec_from_file_location('dl', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
px = M._px_mod(); print('PX_BUILD_OK', flush=True)
torch.manual_seed(0)
N, K = 2304, 8192
W = (torch.randn(N, K, device='cuda') / K ** 0.5).to(torch.bfloat16)
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
with open('/work/.gpu.lock', 'w') as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    for m in (128, 100, 65):
        x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
        ref = (x.double() @ W.double().t())
        outs = {}
        for code in (107, 1107):
            o = torch.empty(m, N, device='cuda', dtype=torch.bfloat16)
            for r in range(5): px.dg_run(W, x, o, 128, 80, 4, code, nodbg)
            torch.cuda.synchronize(); outs[code] = o.clone()
            err = float((o.double() - ref).norm() / ref.norm())
            print(f"m={m} code {code}: rel err {err:.3e}", flush=True)
        print(f"m={m} max |1107 - 107| = {float((outs[1107].float() - outs[107].float()).abs().max()):.3e}", flush=True)
        # determinism over repeated calls
        o2 = torch.empty_like(outs[1107]); diffs = 0
        for r in range(50):
            px.dg_run(W, x, o2, 128, 80, 4, 1107, nodbg); torch.cuda.synchronize()
            diffs += int((o2 != outs[1107]).any())
        print(f"m={m} 1107 nondeterministic calls: {diffs}/50", flush=True)
