"""Bitwise determinism under timing jitter: same inputs, many calls (L2 flushed between some), outputs must match.
usage: python tools/determ7.py sub.py [bs,bs,...] [reps]"""
import sys, importlib.util, torch, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
bss = [int(b) for b in sys.argv[2].split(',')] if len(sys.argv) > 2 else [8, 16, 32, 128, 256]
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 60
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda'); st = sub.prepare(w)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
for bs in bss:
    for seed in (3, 11):
        d = ref.generate_input(bs=bs, sharding='ep8', seed=seed, device='cuda')
        o0 = sub.kernel_fn(d, st).clone(); torch.cuda.synchronize()
        bad = 0
        for r in range(reps):
            if r % 3 == 0:
                flush.mul_(1.0000001)
            o = sub.kernel_fn(d, st); torch.cuda.synchronize()
            if not torch.equal(o, o0):
                bad += 1
        print(f'bs {bs:3d} seed {seed}: {reps} reps, {bad} differ', flush=True)
