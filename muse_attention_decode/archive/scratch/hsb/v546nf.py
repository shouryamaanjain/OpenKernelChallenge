import importlib.util
spec = importlib.util.spec_from_file_location("v546", "/work/muse_attention_decode/sub_v546.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.HS_FAST = False
globals().update({k: getattr(m, k) for k in dir(m) if not k.startswith("__")})
