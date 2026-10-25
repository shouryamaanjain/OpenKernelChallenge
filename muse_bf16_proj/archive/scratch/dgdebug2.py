import os, sys, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v25.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
ext = sub._get_ext()
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
st = {"nodbg": nodbg, "o": W["o"]}
for ch in [("dg", 64, 136, 1, 8), ("dg", 128, 136, 1, 6), ("dg", 128, 136, 2, 4)]:
    for m in (32, 128):
        if (ch[1] == 64) != (m == 32): continue
        x = torch.randn((m, 1024), device='cuda').to(torch.bfloat16)
        out = torch.empty((m, 8192), dtype=torch.bfloat16, device='cuda')
        f = lambda: ext.dg_run(W["o"], x, out, ch[1], ch[2], ch[3], ch[4], nodbg)
        g = sub._graph(f)
        for r in range(5):
            FL.sum(); g.replay()
        torch.cuda.synchronize()
        ref_ = x.double() @ W["o"].double().t()
        print(ch, m, "graph ok", float((out.double() - ref_).norm() / ref_.norm()), flush=True)
