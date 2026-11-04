# LOCAL diagnostic: mq pooler m=32 base (ABL 320 = 256 + 64 stamps) vs EARLY (262464) at a reduced grid; per-warp stamps
import importlib.util, sys, math, fcntl, statistics as st_, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', 'scratch/runs34/mqedbg.py'); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
N, K, m, layer = 1024, 8192, 32, 'pooler'
gen = torch.Generator(device='cuda').manual_seed(5151)
W = ref.generate_weights(ref.WEIGHTS_SEED)
W[layer] = (torch.randn((N, K), generator=gen, device='cuda') / math.sqrt(K)).to(torch.bfloat16)
cands = [('mq', 4, 1, 8, 2, 8, 1, 320), ('mq', 4, 1, 8, 2, 8, 1, 262464)]
M.LAYER_NAMES = [layer]; M.CANDS = {(layer, m): cands}
st = M.prepare(W); ext = M._get_ext()
x = torch.randn(m, K, device='cuda').to(torch.bfloat16); out = torch.empty(m, N, device='cuda', dtype=torch.bfloat16)
fl = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
with open('/work/.gpu.lock', 'w') as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    for ch in cands:
        wst_, el_, en_ = st["plans"][(layer, ch)]
        G = N // (32 * ch[2]); C = ch[2] * ch[3]
        dbg = torch.zeros(G * (C + 1) * 4, dtype=torch.int64, device='cuda')
        rows = []
        for r in range(21):
            dbg.zero_(); fl.sum()
            ext.mq_run(wst_, x, out, st[layer + "_KB"], st[layer + "_base"], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7], 1, dbg, el_, en_)
            torch.cuda.synchronize()
            rows.append(dbg.view(-1, 4).cpu())
        # CF::C consumer warps + 1 producer slot per CTA: rows [G * (C + 1)]
        R = rows[len(rows) // 2]
        per = C + 1
        cons = R.view(G, per, 4)[:, :per - 1, :].double() / 1e3
        prod = R.view(G, per, 4)[:, per - 1, 0].double() / 1e3
        t0s = R.view(G, per, 4)[:, :per - 1, 3].double()
        skew = (t0s.max(dim=1).values - t0s.min(dim=1).values) / 1e3
        print(f"{ch}: warps/CTA {per - 1} | first med {float(cons[:, :, 0].median()):.2f} max {float(cons[:, :, 0].max()):.2f} us | "
              f"loop end med {float(cons[:, :, 1].median()):.2f} max {float(cons[:, :, 1].max()):.2f} | end med {float(cons[:, :, 2].median()):.2f} "
              f"max {float(cons[:, :, 2].max()):.2f} | producer issue done med {float(prod.median()):.2f} max {float(prod.max()):.2f} | CTA start skew med {float(skew.median()):.2f}", flush=True)
