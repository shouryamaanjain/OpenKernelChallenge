"""Phase-1 B (W2 load_b) time per call, consumer warp 0 (DBG_B5), A-only builds at bs 8 / 16, local.
usage: python scratch/bmeas.py sub.py [extra flags...]"""
import sys, importlib.util, fcntl, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.EXTRA_FLAGS = list(sub.EXTRA_FLAGS) + ['-DDBG_B', '-DDBG_B5'] + sys.argv[2:]
sub.TRACE = True
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.empty(64 << 20, dtype=torch.float32, device='cuda')
for bs in (8, 16):
    mod = sub._module(bs)
    calls = rd = ld = seen = warm = 0.0
    for seed in range(8):
        d = ref.generate_input(bs=bs, sharding='ep8', seed=4242 + seed, device='cuda')
        flush.fill_(1.0); torch.cuda.synchronize()
        sub.kernel_fn(d, st); torch.cuda.synchronize()
        tr = mod.get_trace().view(132, 128).cpu().long()
        seen += tr[:, 120].sum().item(); warm += tr[:, 121].sum().item(); calls += tr[:, 123].sum().item(); rd += tr[:, 118].sum().item() * 16; ld += tr[:, 119].sum().item() * 16
    print(f'{sys.argv[1]} {sys.argv[2:]} bs {bs}: loader W2 runs seen {seen / 8 / 132:.2f} warmed {warm / 8 / 132:.2f} | W2 load_b calls/CTA {calls / 8 / 132:.2f} | per call: ready1 {rd / max(calls, 1):.0f} ns, loads+check {ld / max(calls, 1):.0f} ns', flush=True)
