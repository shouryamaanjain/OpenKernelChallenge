"""Correctness at batch sizes above one launch's token limit (chunked launches). usage: python tools/bigbatch.py sub.py"""
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
for bs in (1000, 513, 777, 1024):
    d = ref.generate_input(bs=bs, sharding='ep8', seed=4242 + bs, device='cuda')
    out = sub.kernel_fn(d, st); torch.cuda.synchronize()
    print(bs, ref.check_implementation(d, out, w), flush=True)
