import sys, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
b, ctx, layer, ql = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5])
data = ref.generate_input(batch=b, ctx=ctx, heads="tp8", layer=layer, seed=3, q_len=ql, page=1, device="cuda")
out = impl.kernel_fn(data); torch.cuda.synchronize()
ok, msg = ref.check_implementation(data, ref.collect(data, out)); print(ok, msg[:90])
