# all escapes of selected warpgroups (one one-hot x row each): which list positions are left uncorrected?
import importlib.util, sys, ast, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
layer, m = sys.argv[2].split(':'); m = int(m)
ch = ast.literal_eval(sys.argv[3])
M.CANDS = {(layer, m): [ch]}
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
w = W[layer]; N, K = w.shape
comp = M.compress_bf16(w)
rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
S_ = ch[3]
starts = M.wqxp_starts(K // 64, S_, ch[5]); stt = torch.tensor(starts)
kb = cols // 64; ks = torch.searchsorted(stt, kb, right=True) - 1; n = kb - stt[ks]
cta = (rows // 128) * S_ + ks; h = (rows % 128) // 64; wg = cta * 2 + h
order = torch.argsort(wg * (1 << 20) + n * 64 + cols % 64)
sel = []
for g in torch.unique(wg[order])[:200].tolist():
    ids = order[wg[order] == g].tolist()
    if len(sel) + len(ids) > m: break
    sel += [(g, p, i) for p, i in enumerate(ids)]
x = torch.zeros(m, K, device='cuda', dtype=torch.bfloat16)
for t, (g, p, i) in enumerate(sel): x[t, cols[i]] = 8.0
out = torch.empty((m, N), dtype=torch.bfloat16, device='cuda')
for rep_ in range(4):
    M._run(st, layer, ch, x, out); torch.cuda.synchronize()
    bb = [t for t, (g, p, i) in enumerate(sel) if abs(float(out[t, int(rows[i])]) - float(w[int(rows[i]), int(cols[i])]) * 8) > abs(float(w[int(rows[i]), int(cols[i])]) * 8) * 1e-2 + 1e-12]
    print(f"VEBDBG2 rep {rep_}: bad tokens {bb}", flush=True)
bad = []
for t, (g, p, i) in enumerate(sel):
    r, c = int(rows[i]), int(cols[i])
    wt = float(w[r, c]) * 8
    if abs(float(out[t, r]) - wt) > abs(wt) * 1e-2 + 1e-12:
        bad.append((g, p, int(n[i]), c % 64, r % 64))
cnt = {}
for (g, p, i) in sel: cnt[g] = cnt.get(g, 0) + 1
print(f"VEBDBG2 tested {len(sel)} escapes in {len(cnt)} warpgroups; bad {len(bad)}", flush=True)
for b_ in bad[:30]:
    g = b_[0]
    ns = [int(n[i]) for (gg, p, i) in sel if gg == g]
    print(f"  wg {g} pos {b_[1]} n {b_[2]} kk {b_[3]} r64 {b_[4]} | wg ns {ns}", flush=True)
