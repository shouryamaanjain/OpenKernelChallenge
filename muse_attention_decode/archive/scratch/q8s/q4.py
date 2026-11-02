import importlib.util
spec = importlib.util.spec_from_file_location('v516x', '/work/muse_attention_decode/scratch/q8s/sub_v516x.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.Q8S = True; m.G3_WS = False; m.SPLIT = (4, 2)
globals().update({k: getattr(m, k) for k in dir(m) if not k.startswith('__')})
