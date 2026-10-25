import importlib.util, torch, sys
spec = importlib.util.spec_from_file_location('p24', '/work/muse_bf16_proj/probe/probe24.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m._probe24(torch.device('cuda'))
