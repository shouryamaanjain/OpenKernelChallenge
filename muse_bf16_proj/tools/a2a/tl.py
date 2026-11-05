# per-CTA timelines of wqxp candidates (dbg stamps): python scratch/a2a/tl.py <module.py> layer:m "<cand>" ...
import importlib.util, sys, ast, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
layer, m = sys.argv[2].split(':'); m = int(m)
chs = [ast.literal_eval(a) for a in sys.argv[3:]]
M.CANDS = {(layer, m): chs}
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
ext = M._get_ext()
w = W[layer]; N, K = w.shape
x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
out = torch.empty((m, N), dtype=torch.bfloat16, device='cuda')
fl = torch.empty(64 << 20, dtype=torch.float32, device='cuda')
for ch in chs:
    ust_, esc_, kbs_, stg_, tick_ = st["plans"][(layer, ch)]
    G = (N // 128) * ch[3]
    dbg = torch.zeros(G * 16, dtype=torch.int64, device='cuda')
    runs = []
    for rep in range(8):
        dbg.zero_(); fl.sum(); torch.cuda.synchronize()
        ext.wqxp_run(ust_, x, out, esc_, st[layer + "_KB"], st[layer + "_base"], ch[1], ch[2], ch[3], dbg, ch[4], kbs_, stg_, tick_)
        torch.cuda.synchronize()
        if rep >= 2: runs.append(dbg.view(G, 16).clone())
    r = torch.stack(runs).double()
    t0 = r[:, :, 0].min(dim=1, keepdim=True).values
    rel = ((r - t0[:, :, None]) / 1e3).median(dim=0).values   # us, median over runs
    def q(v): return "/".join(f"{v.quantile(z).item():.2f}" for z in (0.0, 0.5, 1.0))
    names = {0: "start", 1: "first", 5: "loopdone", 9: "vbar", 10: "vtile", 11: "vmma", 2: "loopend", 3: "sent", 4: "recvP", 8: "flagsL2", 6: "end"}
    print(f"TL {layer} m={m} {ch}: " + " | ".join(f"{nm} {q(rel[:, k])}" for k, nm in names.items() if rel[:, k].max() > 0 or k == 0), flush=True)
    for ks in range(ch[3]):
        sel = rel[ks::ch[3]]
        print(f"   rank {ks}: " + " | ".join(f"{nm} {q(sel[:, k])}" for k, nm in names.items() if sel[:, k].max() > 0 or k == 0), flush=True)
