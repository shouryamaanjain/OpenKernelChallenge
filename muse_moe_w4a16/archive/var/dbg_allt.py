import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
bs, seed = int(sys.argv[2]), int(sys.argv[3])
d = ref.generate_input(bs, 'ep8', seed, device='cuda')
r = ref.reference(d, w) if hasattr(ref, 'reference') else None
print('ids', d['topk_ids'].tolist())
for rep in range(6):
    o = sub.kernel_fn(d, st); torch.cuda.synchronize()
    ok, msg = ref.check_implementation(d, o, w)
    if r is not None:
        err = ((o.float() - r.float()).norm(dim=1) / r.float().norm(dim=1).clamp(min=1e-6)).tolist()
        print(rep, ok, msg[:80], ['%.3g' % e for e in err])
    else:
        print(rep, ok, msg[:120])
