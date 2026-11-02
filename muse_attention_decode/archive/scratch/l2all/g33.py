import importlib.util
spec = importlib.util.spec_from_file_location("v499", "/work/muse_attention_decode/sub_v499.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.HEADF_K, m.HEADF_C = 33, 2
m.G3_W128 = False
globals().update({k: getattr(m, k) for k in dir(m) if not k.startswith("__")})
