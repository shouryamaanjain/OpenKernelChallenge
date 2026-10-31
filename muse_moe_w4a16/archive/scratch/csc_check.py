"""bitwise A/B of a CSC build vs its base (same kernel, uncompressed scales) + reference checks, bs 1..40"""
import sys, os, fcntl, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
from reference import generate_weights, generate_input, check_implementation, WEIGHTS_SEED


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


base_p, new_p = sys.argv[1], sys.argv[2]
torch.manual_seed(0)
W = generate_weights(WEIGHTS_SEED, device="cuda")
A = load(base_p, "base"); B = load(new_p, "new")
sa = A.prepare(W); sb = B.prepare(W)
print("csc on:", getattr(B, "_CSC_ON", None), flush=True)
with open("/work/.gpu.lock", "w") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    nbad = 0; nok = 0
    for bs in (1, 2, 3, 4, 5, 8, 9, 12, 16, 17, 24, 31, 32, 33, 40):
        for dist in ("normal", "skewed"):
            for seed in (11, 12, 13):
                d = generate_input(bs, "ep8", seed * 1000 + bs, dist=dist)
                oa = A.kernel_fn(d, sa); ob = B.kernel_fn(d, sb)
                torch.cuda.synchronize()
                same = torch.equal(oa.view(torch.int16), ob.view(torch.int16))
                ok, msg = check_implementation(d, ob, W)
                if not same or not ok:
                    nbad += 1
                    print(f"bs {bs} {dist} seed {seed}: bitwise {same} check {ok} {msg}", flush=True)
                else:
                    nok += 1
    print(f"done: {nok} ok, {nbad} bad", flush=True)
