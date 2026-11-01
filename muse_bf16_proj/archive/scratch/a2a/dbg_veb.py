# per-escape check of a wqxp VEB candidate: one-hot x rows at escape columns; is out[row] = 8 w_true (corrected) or 8 v_dec?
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
base = comp["base"]
idx = torch.randperm(rows.numel())[:m]
x = torch.zeros(m, K, device='cuda', dtype=torch.bfloat16)
for t, i in enumerate(idx.tolist()): x[t, cols[i]] = 8.0
out = torch.empty((m, N), dtype=torch.bfloat16, device='cuda')
M._run(st, layer, ch, x, out); torch.cuda.synchronize()
ok = bad = 0
for t, i in enumerate(idx.tolist()):
    r, c = int(rows[i]), int(cols[i])
    wt = float(w[r, c]) * 8
    vb = (((int(hb[i]) & 0x80) | base) << 8) | int(lb[i])
    vd = float(torch.tensor([vb], dtype=torch.int32).to(torch.int16).view(torch.bfloat16)) * 8
    got = float(out[t, r])
    good = abs(got - wt) <= abs(wt) * 1e-2 + 1e-12
    if good: ok += 1
    else:
        bad += 1
        if bad <= 12: print(f"BAD esc row {r} (tile {r // 128} wg {(r % 128) // 64} r64 {r % 64}) col {c} (kb {c // 64} kk {c % 64}): got {got:.3e} true {wt:.3e} dec {vd:.3e}", flush=True)
print(f"VEBDBG {layer} m={m} {ch}: ok {ok} bad {bad}", flush=True)
# positions of the bad escapes inside their warpgroup's list
S_ = ch[3]
starts = M.wqxp_starts(K // 64, S_, ch[5])
plan = M.plan_wqx_veb(N // 16, K // 64, starts, rows, cols, hb, lb)[:, :136].reshape(-1, 2, 68)
stt = torch.tensor(starts)
for t, i in enumerate(idx.tolist()):
    r, c = int(rows[i]), int(cols[i])
    if abs(float(out[t, r]) - float(w[r, c]) * 8) <= abs(float(w[r, c]) * 8) * 1e-2 + 1e-12:
        continue
    kb = c // 64; ks = int(torch.searchsorted(stt, torch.tensor([kb]), right=True)[0]) - 1; n = kb - starts[ks]
    cta = (r // 128) * S_ + ks; h = (r % 128) // 64
    tab = plan[cta, h]
    cnt = int(tab[66]); recs = [(int(tab[2 * p]) & 63, (int(tab[2 * p]) >> 6) & 63, (int(tab[2 * p]) >> 12) & 63) for p in range(cnt)]
    pos = [p for p, rr in enumerate(recs) if rr == (r % 64, c % 64, n)]
    print(f"BADPOS row {r} n {n} kk {c % 64} cta {cta} h {h}: pos {pos} of {cnt}; ns {[rr[2] for rr in recs]}", flush=True)
