import sys, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
outs = []
for f in sys.argv[1:3]:
    spec = importlib.util.spec_from_file_location("impl" + str(len(outs)), f); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
    data = ref.generate_input(batch=1, ctx=3000, heads="tp8", layer="sliding", seed=3, q_len=1, page=1, device="cuda")
    out = impl.kernel_fn(data).float(); torch.cuda.synchronize(); outs.append(out.view(-1, 64))
a, b = outs
print("rows with nan in B:", torch.isnan(b).any(dim=1).nonzero().view(-1).tolist())
d = (a - b).norm(dim=1) / a.norm(dim=1)
print("rel diff per row:", [round(x, 4) for x in d.tolist()])
