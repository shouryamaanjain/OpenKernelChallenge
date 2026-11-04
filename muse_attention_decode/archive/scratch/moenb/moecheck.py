# Correctness sweep of the MoE session's final candidate on nearby batch sizes (read-only use of their dir).
# reference.generate_input(bs, sharding='ep8', seed) x 5 seeds per bs; prepare once; kernel_fn on a clone of each input;
# reference.check_implementation (relative L2 <= REL_L2_TOL, per-row <= 5x, finite).
import sys, importlib.util, torch
PDIR = "/work/muse_moe_w4a16"
sys.path.insert(0, PDIR)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


ref = load(PDIR + "/reference.py", "reference")
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
sub = load(PDIR + "/sub_v335.py", "sub_v335_chk")
st = sub.prepare(weights)
bss = [int(x) for x in sys.argv[1].split(",")]
fails = []
for bs in bss:
    for k in range(5):
        sd = 31000 + bs * 10 + k
        data = ref.generate_input(bs=bs, sharding="ep8", seed=sd, device="cuda")
        dcopy = {key: (v.clone() if torch.is_tensor(v) else v) for key, v in data.items()}
        out = sub.kernel_fn(dcopy, st)
        torch.cuda.synchronize()
        ok, msg = ref.check_implementation(data, out, weights)
        print(f"bs {bs:4d} seed {sd}: {'ok  ' if ok else 'FAIL'} {msg}", flush=True)
        if not ok:
            fails.append((bs, sd, msg))
print("FAILS", len(fails), fails, flush=True)
