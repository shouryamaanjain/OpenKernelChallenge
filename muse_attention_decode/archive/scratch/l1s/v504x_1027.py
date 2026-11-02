import importlib.util
spec = importlib.util.spec_from_file_location('v504x', '/work/muse_attention_decode/scratch/l1s/sub_v504x.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.LEAN_D1S_VAR = 1027
globals().update({k: getattr(m, k) for k in dir(m) if not k.startswith('__')})
