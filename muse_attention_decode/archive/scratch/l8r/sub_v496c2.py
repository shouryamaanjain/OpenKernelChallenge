import importlib.util
spec = importlib.util.spec_from_file_location("v496", "/work/muse_attention_decode/sub_v496.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.HEADF_K, m.HEADF_C = 33, 2
globals().update({k: getattr(m, k) for k in dir(m) if not k.startswith("__")})
