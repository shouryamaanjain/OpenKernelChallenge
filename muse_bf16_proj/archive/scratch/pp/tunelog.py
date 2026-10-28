# run a built submission's prepare() (its in-run tuner) and print the [tune] lines of the given layers
# usage (container): python scratch/pp/tunelog.py <module.py> [layer:m ...]
import importlib.util, sys, io, contextlib
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
want = set(sys.argv[2:])
if want:
    M.CANDS = {k: v for k, v in M.CANDS.items() if f"{k[0]}:{k[1]}" in want}
import os
W = ref.generate_weights(int(os.environ.get("WSEED", ref.WEIGHTS_SEED)))
M.prepare(W)
