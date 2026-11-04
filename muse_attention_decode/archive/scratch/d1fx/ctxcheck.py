# correctness of decode1 full over many contexts: python3 ctxcheck.py SUB "K=V|K=V" ctx1,ctx2,...
import sys, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for kv in filter(None, sys.argv[2].split("|")):
    k, v = kv.split("="); setattr(m, k, eval(v))
fails = 0
for ctx in [int(x) for x in sys.argv[3].split(",")]:
    for seed in (3, 4):
        for dist in ("coherent", "edges"):
            data = ref.generate_input(batch=1, ctx=ctx, heads="tp8", layer="full", seed=seed, q_len=1, dist=dist, page=1, device="cuda")
            for rep in range(2):
                out = m.kernel_fn(data); torch.cuda.synchronize()
                ok, msg = ref.check_implementation(data, ref.collect(data, out))
                if not ok: fails += 1; print("FAIL ctx", ctx, "seed", seed, dist, msg[:150], flush=True)
print(sys.argv[2], "fails", fails, flush=True)
