"""compute-sanitizer driver for the decode layer's SUB (default sub_final48x.py, a copy in this directory): ONE process
runs prepare() once and then each case in ONLY (keys like bench0 / test7), taking /work/.gpu.lock (flock) itself around
prepare and around every case, so other sessions' runs slip in between cases. Reads the layer's reference.py /
cases.json read-only; local_start fields come from scratch/layer/case_ls.json (precomputed without the sanitizer).
usage (in the okc container, NOT under flock): compute-sanitizer --tool T ... python3 -u scratch/layer/sanlock48.py"""
import fcntl, importlib.util, json, os, sys, time, traceback
import torch

LDIR = "/work/muse_decode_layer"
sys.path.insert(0, LDIR)
T0 = time.time()


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:.0f}s]", *a, flush=True)


class Lock:
    def __enter__(self):
        self.f = open("/work/.gpu.lock", "a")
        t = time.time()
        fcntl.flock(self.f, fcntl.LOCK_EX)
        log(f"lock acquired (waited {time.time() - t:.0f}s)")
        return self

    def __exit__(self, *e):
        torch.cuda.synchronize()
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()
        log("lock released")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


ref = load(f"{LDIR}/reference.py", "reference")
cases = json.load(open(f"{LDIR}/cases.json"))
LS = json.load(open("/work/muse_moe_w4a16/scratch/layer/case_ls.json"))
sub = load("/work/muse_moe_w4a16/scratch/layer/" + os.environ.get("SUB", "sub_final48x.py"), "layersub")
log("modules loaded")
with Lock():
    torch.manual_seed(0)
    weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
    torch.cuda.synchronize()
    log("weights generated")
    state = sub.prepare(weights)
    torch.cuda.synchronize()
    log("prepared")
for key in os.environ.get("ONLY", "bench0,bench6,bench2,bench4,test7,test9").split(","):
    kind, i = ("test", int(key[4:])) if key.startswith("test") else ("bench", int(key[5:]))
    case = (cases["tests"] if kind == "test" else cases["benchmarks"])[i]
    tag = f"{key} {({k: v for k, v in case.items() if k in ('batch', 'layer', 'load', 'q_len', 'ctx')})}"
    try:
        with Lock():
            data = ref.generate_input(**{**case, "seed": case.get("seed", 9000 + i), "local_start": LS[key]}, device="cuda")
            torch.cuda.synchronize()
            t = time.time()
            out = sub.kernel_fn(data, state)
            torch.cuda.synchronize()
            log(f"{tag}: ran in {time.time() - t:.0f}s (local_start {LS[key]})")
            del data, out
            torch.cuda.empty_cache()
    except Exception as e:  # noqa: BLE001
        log(f"{tag}: EXCEPTION {type(e).__name__}: {str(e)[:300]}")
        traceback.print_exc()
        if "illegal" in str(e) or "misaligned" in str(e) or "unspecified launch" in str(e):
            break
log("SANLOCK RUN DONE")
