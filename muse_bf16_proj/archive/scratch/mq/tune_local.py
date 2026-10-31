# run a submission / sweep module's prepare() (its tuner prints [tune] lines) on the judge-like weights; hold the GPU lock
import importlib.util, sys, os, time
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(int(os.environ.get('WSEED', ref.WEIGHTS_SEED)))
t0 = time.time()
st = M.prepare(W)
print("prepare", round(time.time() - t0, 1), "s")
