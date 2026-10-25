# timeline of dg configs (cold L2): start / first / loopend / parted / end / recvd / stored, min/median/max over CTAs
import os, sys, statistics, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', os.environ.get('SUB', '/work/muse_bf16_proj/sub_v36.py')); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
ext = sub._get_ext()
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
dbg = torch.zeros(8192, dtype=torch.int64, device='cuda')
for spec_ in sys.argv[1:]:
    layer, m, *cfg = spec_.split(':'); m = int(m); cfg = tuple(int(v) for v in cfg)
    w = W[layer].contiguous(); n = w.shape[0]
    x = torch.randn((m, w.shape[1]), device='cuda').to(torch.bfloat16)
    o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
    G = ((n + cfg[1] - 1) // cfg[1]) * cfg[2] * ((m + cfg[0] - 1) // cfg[0])
    runs = []
    for rep in range(9):
        dbg.zero_(); FL.sum(); torch.cuda.synchronize()
        ext.dg_run(w, x, o, *cfg, dbg); torch.cuda.synchronize()
        d = dbg.view(-1, 8)[:G, :7].cpu().double(); d = (d - d[:, 0].min()) / 1e3; runs.append(d)
    d = torch.stack(runs).median(dim=0).values
    print(f"{layer} m={m} {cfg} G={G}: " + " | ".join(f"{nm} {float(d[:, k].min()):.2f}/{float(d[:, k].median()):.2f}/{float(d[:, k].max()):.2f}" for k, nm in enumerate(["start", "first", "loopend", "parted", "end", "recvd", "stored"])), flush=True)
