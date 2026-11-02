import importlib.util, sys
spec = importlib.util.spec_from_file_location("v494", "/work/muse_attention_decode/sub_v494.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.LEAN_D1S_VAR = 2051; m.LEAN_V1S_VAR = 2115
globals().update({k: getattr(m, k) for k in dir(m) if not k.startswith("__")})
