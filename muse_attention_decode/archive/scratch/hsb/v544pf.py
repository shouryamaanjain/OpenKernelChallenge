import importlib.util
spec = importlib.util.spec_from_file_location("v544", "/work/muse_attention_decode/sub_v544.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.G3_PIPE = True; m.G3_PIPE_V1F = True; m.G3_F1 = True
globals().update({k: getattr(m, k) for k in dir(m) if not k.startswith("__")})
