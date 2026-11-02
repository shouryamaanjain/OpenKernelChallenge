# Count the GPU operations (kernels, memsets, memcpys) one call of each H200-picked route launches, i.e. the nodes of
# its CUDA graph: every extra node costs ~1 us of launch gap inside a replay.
#   (container) python scratch/peer/count_kernels.py scratch/runs31/sub_v142.py scratch/peer/h200_picks_v134.txt
import importlib.util, sys, ast, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.profiler import profile, ProfilerActivity
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
picks = []
for line in open(sys.argv[2]):
    layer, m, ch = line.split(' ', 2)
    picks.append((layer, int(m), ast.literal_eval(ch.strip())))
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
for layer, m, ch in picks:
    if ch not in M.CANDS.get((layer, m), []):
        print(f"{layer:9s} m={m:<4d} {ch}: not in this build's CANDS"); continue
    n = ref.out_features(layer, m); K = ref.LAYERS[layer][1]
    x = (torch.randn((m, K), device='cuda') * 0.5).to(torch.bfloat16)
    out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device='cuda')
    for _ in range(3): M._run(st, layer, ch, x, out)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        M._run(st, layer, ch, x, out); torch.cuda.synchronize()
    evs = [e for e in prof.events() if e.device_type.name == 'CUDA']
    names = [e.name[:60] for e in evs]
    print(f"{layer:9s} m={m:<4d} {str(ch)[:48]:48s} ops {len(evs)}: " + ' | '.join(names), flush=True)
