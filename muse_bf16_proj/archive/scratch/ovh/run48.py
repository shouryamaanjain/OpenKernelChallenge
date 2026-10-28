import importlib.util, sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('p48', '/work/muse_bf16_proj/probe/probe48.py'); p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
p.prepare(ref.generate_weights(ref.WEIGHTS_SEED))
