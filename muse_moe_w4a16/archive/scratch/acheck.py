"""A-path correctness: bs 2..16 (A-only buckets) x seeds x normal/skewed, eager, against the reference; plus a
bitwise comparison against a second file's output (same inputs) when given."""
import sys, importlib.util, torch, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
def load(p, name):
    spec = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
sub = load(sys.argv[1], 'sub')
other = load(sys.argv[2], 'oth') if len(sys.argv) > 2 else None
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w); st2 = other.prepare(w) if other else None
torch.cuda.synchronize()
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
bad = n = diff = 0
for bs in (2, 3, 4, 5, 6, 8, 9, 12, 16):
    for seed in (1, 2, 3, 4):
        for dist in ("normal", "skewed"):
            d = ref.generate_input(bs, 'ep8', seed=seed * 1000 + bs, dist=dist, device='cuda')
            out = sub.kernel_fn(d, st).clone(); torch.cuda.synchronize()
            ok, msg = ref.check_implementation(d, out, w)
            n += 1
            if not ok: bad += 1; print('FAIL', bs, seed, dist, msg, flush=True)
            if other is not None:
                o2 = other.kernel_fn(d, st2); torch.cuda.synchronize()
                if not torch.equal(out, o2): diff += 1
print(f"acheck {sys.argv[1]}: {n - bad}/{n} pass, bitwise-different vs other: {diff}", flush=True)
