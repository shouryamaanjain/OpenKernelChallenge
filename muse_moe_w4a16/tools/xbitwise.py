"""Bitwise cross-build check: the same inputs through the base build and flag variants must give identical outputs
(scheduling / code-shape flags do not change any arithmetic). usage: python tools/xbitwise.py sub.py 'FLAGS1' 'FLAGS2' ...
(each FLAGS = space-separated -D flags; the first argument after sub.py is compared against the base build)"""
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
path = sys.argv[1]
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
def load(flags):
    spec = importlib.util.spec_from_file_location('sub' + str(abs(hash(flags))), path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    m.EXTRA_FLAGS = flags.split() if flags else []
    return m
inputs = []
for bs in (1, 4, 8, 16, 32, 33, 128, 256, 257):
    for seed in range(3):
        inputs.append(ref.generate_input(bs=bs, sharding='ep8', seed=4242 + 31 * seed + bs, device='cuda'))
inputs.append(ref.generate_input(bs=128, sharding='ep8', seed=99, dist='skewed', device='cuda'))
base = load('')
st = base.prepare(w)
outs = [base.kernel_fn(d, st).clone() for d in inputs]
torch.cuda.synchronize()
for flags in sys.argv[2:]:
    m = load(flags)
    st2 = m.prepare(w)
    bad = 0
    for i, d in enumerate(inputs):
        for rep in range(2):
            o = m.kernel_fn(d, st2)
            torch.cuda.synchronize()
            if not torch.equal(o, outs[i]):
                bad += 1
    print(f'{flags:40s}: {bad} of {2 * len(inputs)} outputs differ from the base build', flush=True)
