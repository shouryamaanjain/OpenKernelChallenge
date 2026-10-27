import sys, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
for kv in sys.argv[2].split("|"):
    if kv: k, v = kv.split("=", 1); setattr(impl, k, eval(v))
data = ref.generate_input(batch=1, ctx=3000, heads="tp8", layer="sliding", seed=3, q_len=1, page=1, device="cuda")
out = impl.kernel_fn(data); torch.cuda.synchronize()
ok, msg = ref.check_implementation(data, ref.collect(data, out)); print(sys.argv[2], ok, msg[:90])
