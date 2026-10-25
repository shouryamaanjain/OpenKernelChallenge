import importlib.util, torch, sys
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('p26', '/work/muse_bf16_proj/probe/probe26.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
W = ref.generate_weights(ref.WEIGHTS_SEED)
m._probe26(torch.device('cuda'), W)
