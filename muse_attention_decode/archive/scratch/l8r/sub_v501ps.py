import importlib.util
spec = importlib.util.spec_from_file_location("v501x", "/work/muse_attention_decode/scratch/l8r/sub_v501x.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.SLIDE_PS = (16, 32)
globals().update({k: getattr(m, k) for k in dir(m) if not k.startswith("__")})
