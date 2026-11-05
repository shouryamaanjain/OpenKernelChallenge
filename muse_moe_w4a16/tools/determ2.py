"""Which rows differ between runs (same input): python tools/determ2.py sub.py bs seed reps"""
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda'); st = sub.prepare(w)
d = ref.generate_input(bs=int(sys.argv[2]), sharding='ep8', seed=int(sys.argv[3]), device='cuda')
ids = d['topk_ids'] - d['config']['local_start']
cnt = torch.bincount(ids[(ids >= 0) & (ids < 32)].long(), minlength=32)
o0 = sub.kernel_fn(d, st).float().clone(); torch.cuda.synchronize()
seen = {}
for r in range(int(sys.argv[4])):
    o = sub.kernel_fn(d, st).float(); torch.cuda.synchronize()
    dr = (o - o0).abs().amax(1)
    rows = torch.nonzero(dr > 0).flatten().tolist()
    for t in rows:
        seen[t] = seen.get(t, 0) + 1
print('expert counts (local):', {e: int(c) for e, c in enumerate(cnt.tolist()) if c > 0})
for t, c in sorted(seen.items())[:20]:
    loc = [(int(e), int(cnt[e])) for e in ids[t].tolist() if 0 <= e < 32]
    print(f'token {t}: differs in {c} runs; local routes (expert, expert count): {loc}')
