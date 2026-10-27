# agent_router3: kernel_fn at off-bucket m with each rtx candidate forced as the bucket's choice (judge checker).
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
M._time = lambda graphs, reps=101: [0.0] * len(graphs)   # skip the tuner timing (correctness run only)
st = M.prepare(W)
bad = 0
for b, ms in ((128, (33, 64, 100, 127, 128)), (256, (129, 200, 255, 256))):
    for ch in [c for c in M.CANDS[("router", b)] if c[0] == "rtx"]:
        st["choice"][("router", b)] = ch
        res = []
        for m in ms:
            for dist in ("normal", "outliers"):
                for rep in range(2):   # twice: the epoch protocol across calls
                    data = ref.generate_input(m, "router", seed=2000 + m + rep, dist=dist)
                    out = M.kernel_fn(data, st); torch.cuda.synchronize()
                    ok, msg = ref.check_implementation(data, out, W)
                    bad += not ok
                    res.append(ok)
        print(f"forced bucket {b} {ch}: {sum(res)}/{len(res)} pass at m={ms}", flush=True)
print("force_near bad", bad)
