import importlib.util
spec = importlib.util.spec_from_file_location("v474", "/work/muse_attention_decode/sub_v474.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.DECODE_W8 = True
globals().update({k: getattr(m, k) for k in dir(m) if not k.startswith("__")})
