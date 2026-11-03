import importlib.util
spec = importlib.util.spec_from_file_location("v543", "/work/muse_attention_decode/scratch/hsb/sub_v543.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.L1_SPEC_HS = (16, 32)
globals().update({k: getattr(m, k) for k in dir(m) if not k.startswith("__")})
