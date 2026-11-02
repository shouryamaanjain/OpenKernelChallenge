import importlib.util
spec = importlib.util.spec_from_file_location("v495", "/work/muse_attention_decode/sub_v495.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.G3_W128_ER = False
globals().update({k: getattr(m, k) for k in dir(m) if not k.startswith("__")})
