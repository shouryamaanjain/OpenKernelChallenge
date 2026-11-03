# Judge-style vs tuner-style ranking of candidates for one bucket, in ONE process on the same state and inputs:
#   judge: each candidate's kernel_fn graph paired with the SGLang baseline graph exactly as harness/run.py does
#          (flush before every replay, swapped order per rep, median of pair-summed ratios), rounds interleaved
#   tuner: the candidates' graphs alternated with each other (the _time / ctime scheme), median minus the fixed cost
# usage (container, holds the GPU lock itself): python scratch/runs33/pairtest.py <module.py> <layer>:<m> <load> "<cand>" ...
import importlib.util, sys, statistics, ast, json, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj'); sys.path.insert(0, '/work/harness')
import reference as ref
import run as H
SRC, LM, LOAD = sys.argv[1:4]
layer, m = LM.split(':'); m = int(m)
cands = [ast.literal_eval(a) for a in sys.argv[4:]]
M = H.load_module(SRC, 'submission')
b = M._bucket(m)
M.CANDS = {(layer, b): cands}
W = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = M.prepare(W)
base = H.load_module('/work/muse_bf16_proj/baseline.py', 'baseline'); bst = base.prepare(W)
case = [c for c in json.load(open('/work/muse_bf16_proj/cases.json'))['benchmarks'] if c['load'] == LOAD and c['layer'] == layer and c['m'] == m][0]
data = H.gen(ref, case, W, seed=case['seed'])
gs = []
for c in cands:
    st['choice'][(layer, b)] = c
    g, _ = H.capture(lambda d: M.kernel_fn(d, st), data); gs.append(g)
gb, _ = H.capture(lambda d: base.kernel_fn(d, bst), data)
z = torch.zeros(1, device='cuda')
gz = torch.cuda.CUDAGraph()
with torch.cuda.graph(gz): z.add_(1)
with open('/work/.gpu.lock', 'w') as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    fixed = H.graph_fixed_cost()
    print(f"fixed {fixed:.2f}", flush=True)
    J = [[] for _ in cands]; T = [[] for _ in cands]
    for rnd in range(6):
        order = list(range(len(cands))) if rnd % 2 == 0 else list(reversed(range(len(cands))))
        for i in order:
            t = H.time_pair([gs[i], gb], 40, fixed)
            J[i].append(statistics.median((t[1][k] + t[1][k + 1]) / (t[0][k] + t[0][k + 1]) for k in range(0, 39, 2)))
        t = H.time_pair(gs + [gz], 41, 0.0)
        tz = statistics.median(t[-1])
        for i in range(len(cands)): T[i].append(statistics.median(t[i]) - tz)
        print(f"[{rnd}] judge " + " ".join(f"{J[i][-1]:.3f}" for i in range(len(cands))) + " | tuner " + " ".join(f"{T[i][-1]:.2f}" for i in range(len(cands))), flush=True)
    for i, c in enumerate(cands):
        print(f"{c}: judge median {statistics.median(J[i]):.3f}  tuner median {statistics.median(T[i]):.2f}", flush=True)
