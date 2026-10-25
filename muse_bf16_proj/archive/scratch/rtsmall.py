import os, sys, statistics, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v31.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
W = ref.generate_weights(ref.WEIGHTS_SEED)
cands = [("rt2",), ("rtw", 64, 32, 8, 8), ("rtw", 64, 32, 16, 8), ("rtw", 64, 64, 16, 4), ("rtw", 64, 64, 8, 8), ("cublas2",)]
sub.CANDS = {("router", 16): cands, ("router", 32): cands}
for k in list(sub.CANDS):
    pass
st = sub.prepare(W)
