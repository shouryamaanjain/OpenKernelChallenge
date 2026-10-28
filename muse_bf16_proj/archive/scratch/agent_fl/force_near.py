# agent_fl: kernel_fn at every m of a bucket with each fl candidate forced as the bucket's choice (the judge's checker,
# normal + outlier inputs, twice each). usage (container): python scratch/agent_fl/force_near.py sub_vfl.py
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
M._time = lambda graphs, reps=101: [0.0] * len(graphs)   # skip the tuner timing (correctness run only)
st = M.prepare(W)
bad = 0
for (layer, b), cands in M.CANDS.items():
    for ch in [c for c in cands if c[0] == "fl"]:
        st["choice"][(layer, b)] = ch
        res = []
        for m in (range(1, 2) if b == 1 else range(2, 9)):
            for dist in ("normal", "outliers"):
                for rep in range(2):
                    data = ref.generate_input(m, layer, seed=3000 + 17 * m + rep, dist=dist)
                    out = M.kernel_fn(data, st); torch.cuda.synchronize()
                    ok, msg = ref.check_implementation(data, out, W)
                    bad += not ok
                    res.append(ok)
                    if not ok: print(f"   FAIL {layer} m={m} {dist} {ch}: {msg}", flush=True)
        print(f"forced {layer} bucket {b} {ch}: {sum(res)}/{len(res)} pass", flush=True)
print("force_near bad", bad)
