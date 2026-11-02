# MX check + A/B (H100): every qkv m=1 / 8 MX twin vs its base candidate. Dense random x: relative max error vs float64
# (FP32-accumulation level expected for both; a k-permutation slip in mx_pack would be O(1)) and BF16 agreement with the
# base. Then cold graph replays (256 MB read flush before each, interleaved, median of 201) of base vs twin, us.
#   (container, under the GPU lock) python scratch/runs31/mx_ab.py scratch/runs31/sub_v143mx.py
import importlib.util, sys, os, statistics, torch
WARM = os.environ.get('WARM') == '1'   # warm L2: GPU-side spin (no flush) before each replay, the H200-like ALU regime
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
B58 = 1 << 58
W = ref.generate_weights(ref.WEIGHTS_SEED)
M.LAYER_NAMES = ['qkv_gate']
M.CANDS = {k: v for k, v in M.CANDS.items() if k[0] == 'qkv_gate' and k[1] in (1, 8)}
st = M.prepare(W)
w = W['qkv_gate']
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
z = torch.zeros(1, device='cuda'); gfix = M._graph(lambda: z.add_(1))
for m in (1, 8):
    g = torch.Generator(device='cuda').manual_seed(100 + m)
    x = torch.randn((m, 8192), generator=g, device='cuda').to(torch.bfloat16)
    r = x.double() @ w.double().t()
    pairs = [(c[:5] + (c[5] & ~B58,), c) for c in M.CANDS[('qkv_gate', m)] if c[0] == 'rd' and len(c) > 5 and c[5] & B58]
    for base, mx in pairs:
        if base not in M.CANDS[('qkv_gate', m)]:
            continue
        ob = torch.empty((m, 2304), dtype=torch.bfloat16, device='cuda'); om = torch.empty_like(ob)
        M._run(st, 'qkv_gate', base, x, ob); M._run(st, 'qkv_gate', mx, x, om); torch.cuda.synchronize()
        eb = float((ob.double() - r).abs().max() / r.abs().max()); em = float((om.double() - r).abs().max() / r.abs().max())
        ex = float((om[:, 2112:].double() - r[:, 2112:]).abs().max() / r[:, 2112:].abs().max())
        agree = float((ob == om).double().mean())
        gb = M._graph(lambda: M._run(st, 'qkv_gate', base, x, ob)); gm = M._graph(lambda: M._run(st, 'qkv_gate', mx, x, om))
        ev = {k: [] for k in ('b', 'm', 'f')}
        for i in range(201):
            for k, gg in (('b', gb), ('m', gm), ('f', gfix)) if i % 2 == 0 else (('m', gm), ('b', gb), ('f', gfix)):
                torch.cuda._sleep(40000) if WARM else FL.sum()
                a, bb = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gg.replay(); bb.record(); ev[k].append((a, bb))
        torch.cuda.synchronize()
        t = {k: statistics.median(a.elapsed_time(bb) * 1e3 for a, bb in v) for k, v in ev.items()}
        print(f"m={m} {base[1:5]} {base[5]}: rel err base {eb:.1e} MX {em:.1e} (extra rows {ex:.1e}) | bf16 equal {agree:.4f} | "
              f"cold us base {t['b'] - t['f']:.2f} MX {t['m'] - t['f']:.2f} -> {t['m'] - t['b']:+.2f}", flush=True)
