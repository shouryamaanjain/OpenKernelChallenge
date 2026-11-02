import importlib.util
spec = importlib.util.spec_from_file_location("v498fl", "/work/muse_attention_decode/scratch/l8r/sub_v498fl.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.G3_WS = True; m.G3_WS_FL = 3
globals().update({k: getattr(m, k) for k in dir(m) if not k.startswith("__")})
