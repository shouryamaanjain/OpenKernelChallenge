import importlib.util
spec = importlib.util.spec_from_file_location("v493", "/work/muse_attention_decode/sub_v493.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.G3_OV = 1
globals().update({k: getattr(m, k) for k in dir(m) if not k.startswith("__")})
