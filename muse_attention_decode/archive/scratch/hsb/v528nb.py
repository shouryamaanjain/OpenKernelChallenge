import importlib.util
spec = importlib.util.spec_from_file_location("v528", "/work/muse_attention_decode/sub_v528.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.Q_BAL = False
m.Q_PIPE_BATCHES = (16, 32)
globals().update({k: getattr(m, k) for k in dir(m) if not k.startswith("__")})
