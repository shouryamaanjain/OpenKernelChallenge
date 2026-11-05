"""Edge-case routings: no local routes, one local route, all routes to one expert, odd batch sizes. usage: python tools/edgecases.py sub.py"""
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
def mk(bs, ids):
    g = torch.Generator().manual_seed(bs)
    x = torch.randn((bs, 4096), generator=g).to(torch.bfloat16)
    tw = torch.rand((bs, 8), generator=g); tw = tw / tw.sum(-1, keepdim=True)
    return {"hidden_states": x.cuda(), "topk_ids": ids.to(torch.int32).cuda(), "topk_weights": tw.float().cuda(),
            "config": {"bs": bs, "d_hidden": 4096, "d_expert": 4096, "n_experts": 256, "local_start": 0, "local_count": 32,
                       "top_k": 8, "sharding": "ep8"}}
cases = []
cases.append(('no local routes bs1', mk(1, torch.arange(40, 48).view(1, 8))))
cases.append(('no local routes bs7', mk(7, (torch.arange(56).view(7, 8) % 200) + 40)))
ids = (torch.arange(8).view(1, 8) + 40); ids[0, 3] = 5
cases.append(('one local route', mk(1, ids)))
ids = torch.stack([torch.tensor([7] + [100 + i for i in range(7)]) for _ in range(64)])
cases.append(('64 tokens all on expert 7', mk(64, ids)))
ids = torch.stack([torch.tensor([3, 9] + [100 + i for i in range(6)]) for _ in range(300)])
cases.append(('300 tokens on experts 3 and 9', mk(300, ids)))
for bs in (2, 3, 5, 9, 17, 63, 65, 200, 300):
    cases.append((f'random bs {bs}', ref.generate_input(bs=bs, sharding='ep8', seed=777 + bs, device='cuda')))
bad = 0
for _ in range(2):
    for name, d in cases:
        out = sub.kernel_fn(d, st); torch.cuda.synchronize()
        ok, msg = ref.check_implementation(d, out, w)
        if not ok or not torch.isfinite(out.float()).all():
            bad += 1
            print('FAIL', name, msg, flush=True)
print('edge cases done, failures:', bad)
