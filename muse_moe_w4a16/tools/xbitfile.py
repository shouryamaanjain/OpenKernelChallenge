"""Bitwise cross-FILE check: the same inputs through sub A and sub B (each with its own prepare state) must give
identical outputs. usage: python tools/xbitfile.py a.py b.py"""
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
def load(path, tag):
    spec = importlib.util.spec_from_file_location(tag, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m
inputs = []
for bs in (1, 2, 4, 8, 9, 16, 17, 32, 33, 128, 256, 257):
    for seed in range(3):
        inputs.append(ref.generate_input(bs=bs, sharding='ep8', seed=4242 + 31 * seed + bs, device='cuda'))
for bs in (8, 16, 32, 128):
    inputs.append(ref.generate_input(bs=bs, sharding='ep8', seed=99 + bs, dist='skewed', device='cuda'))
a, b = load(sys.argv[1], 'suba'), load(sys.argv[2], 'subb')
sa = a.prepare(w)
outs = [a.kernel_fn(d, sa).clone() for d in inputs]
torch.cuda.synchronize()
sb = b.prepare(w)
bad = 0
order = list(range(len(inputs))) + list(reversed(range(len(inputs))))  # alternate batch sizes / builds call to call
for i in order:
    o = b.kernel_fn(inputs[i], sb)
    torch.cuda.synchronize()
    if not torch.equal(o, outs[i]):
        bad += 1
        print('DIFF', i, inputs[i]['hidden_states'].shape[0], float((o.float() - outs[i].float()).abs().max()))
print(f'{sys.argv[2]} vs {sys.argv[1]}: {bad} of {len(order)} outputs differ', flush=True)
