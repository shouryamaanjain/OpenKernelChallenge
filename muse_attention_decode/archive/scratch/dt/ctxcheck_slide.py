# correctness of a submission on batched sliding decode over several contexts / batches / dists (check_implementation)
import sys, importlib.util, torch, itertools
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
fails = 0; n = 0
for batch, ctx, dist, spread, layer in itertools.product((16, 32), (5, 100, 1000, 2047, 2049, 3000, 20000), ("soft", "edges"), ("agentic", "fixed"), ("sliding",)):
    for seed in (3, 11):
        data = ref.generate_input(batch=batch, ctx=ctx, heads="tp8", layer=layer, seed=seed, q_len=1, spread=spread, dist=dist, page=1, device="cuda")
        out = m.kernel_fn(data); torch.cuda.synchronize()
        ok, msg = ref.check_implementation(data, ref.collect(data, out) if hasattr(ref, 'collect') else out)
        n += 1
        if not ok:
            fails += 1; print("FAIL", batch, ctx, dist, spread, seed, msg[:200])
for batch, ctx in ((1, 5), (1, 3000), (1, 20001), (1, 80000), (1, 130000)):
    for dist in ("coherent", "edges"):
        data = ref.generate_input(batch=batch, ctx=ctx, heads="tp8", layer="full", seed=5, q_len=1, spread="fixed", dist=dist, page=1, device="cuda")
        out = m.kernel_fn(data); torch.cuda.synchronize()
        ok, msg = ref.check_implementation(data, ref.collect(data, out) if hasattr(ref, 'collect') else out); n += 1
        if not ok: fails += 1; print("FAIL full", batch, ctx, dist, msg[:200])
print(f"{sys.argv[1].split('/')[-1]}: {fails} fails / {n}")
