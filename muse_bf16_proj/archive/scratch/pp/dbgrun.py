# prepare() a built submission for one candidate with _run wrapped (prints before / after each call, synchronizing)
import importlib.util, sys, ast, time, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
layer, m = sys.argv[2].split(':'); m = int(m)
ch = ast.literal_eval(sys.argv[3])
M.CANDS = {(layer, m): [ch]}
orig = M._run
cnt = [0]
def wrapped(st, layer_, ch_, x, out):
    cnt[0] += 1
    if cnt[0] <= 3: print(f"_run #{cnt[0]} {layer_} m={x.shape[0]} {ch_} ...", flush=True)
    orig(st, layer_, ch_, x, out)
    if cnt[0] <= 3:
        torch.cuda.synchronize(); print(f"_run #{cnt[0]} done", flush=True)
M._run = wrapped
W = ref.generate_weights(ref.WEIGHTS_SEED)
t0 = time.time(); print("prepare start", flush=True)
st = M.prepare(W)
print(f"prepare done {time.time() - t0:.0f}s", flush=True)
