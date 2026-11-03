import importlib.util
spec = importlib.util.spec_from_file_location("v533", "/work/muse_attention_decode/sub_v533.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.F8_K16, m.F8_C16 = 16, 1
globals().update({k: getattr(m, k) for k in dir(m) if not k.startswith("__")})
