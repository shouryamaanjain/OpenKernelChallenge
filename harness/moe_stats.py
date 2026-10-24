import json, sys, torch
sys.path.insert(0, 'muse_moe_w4a16')
import reference as ref
cases = json.load(open('muse_moe_w4a16/cases.json'))
for c in cases['benchmarks'] + cases['tests']:
    for seed in ([c['seed']] if 'seed' in c else [1]) + [7, 8, 9]:
        d = ref.generate_input(**{**c, 'seed': seed}, device='cuda')
        ids = d['topk_ids'].long()
        loc = ids[ids < 32]
        cnt = torch.bincount(loc, minlength=32)
        print(c.get('load', 'test'), c['bs'], c.get('dist', 'normal'), 'seed', seed, 'pairs', int(loc.numel()), 'distinct', int((cnt > 0).sum()), 'max/expert', int(cnt.max()), 'tokens w/ local', int((ids < 32).any(1).sum()))
