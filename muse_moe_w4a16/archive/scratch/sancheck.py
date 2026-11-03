# a few kernel_fn calls of a submission at given batch sizes (for compute-sanitizer): python scratch/sancheck.py sub.py 32,128
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
st = sub.prepare(w); torch.cuda.synchronize()
for bs in [int(b) for b in sys.argv[2].split(",")]:
    for seed in (41001, 41004, 20059):
        d = ref.generate_input(bs=bs, sharding='ep8', seed=seed, device='cuda')
        o = sub.kernel_fn(d, st); torch.cuda.synchronize()
        print(bs, seed, ref.check_implementation(d, o, w)[0], flush=True)
print("SANCHECK DONE", flush=True)
