import importlib.util
spec = importlib.util.spec_from_file_location("v537", "/work/muse_attention_decode/scratch/hsb/sub_v537.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.SL_PTPF_BATCHES = (16,32,)
globals().update({k: getattr(m, k) for k in dir(m) if not k.startswith("__")})
