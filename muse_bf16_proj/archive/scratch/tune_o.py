import os, sys, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v25.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
keep = sys.argv[1].split(',')
sub.CANDS = {k: v for k, v in sub.CANDS.items() if f"{k[0]}:{k[1]}" in keep}
print(sub.CANDS, flush=True)
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = sub.prepare(W)
print("prepare ok", flush=True)
