import sys, json, torch, math, collections
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
for ci in (4, 5):
    case = cases['benchmarks'][ci]
    extra, nexp, hist = 0, 0, collections.Counter()
    for seed in range(100):
        c = dict(case); c['seed'] = 7000 + seed
        d = ref.generate_input(**c, device='cpu')
        ids = d['topk_ids'] - d['config']['local_start']
        ids = ids[(ids >= 0) & (ids < 32)]
        cnt = torch.bincount(ids.flatten(), minlength=32)
        for n in cnt.tolist():
            if n == 0: continue
            nexp += 1
            if n >= 9:
                P = math.ceil(n / 64)
                extra += P - 1
                hist[min(n // 16 * 16, 160)] += 1
    print(f"bs {case['bs']}: experts/run {nexp/100:.1f}, extra weight passes/run {extra/100:.2f} ({100*extra/nexp:.1f}% of bytes); token-count histogram (W experts, by 16): {sorted(hist.items())}")
