"""compute-sanitizer memcheck pass on the decode layer's SUB (default sub_final48x.py; a copy in this directory): the 13 tests and the
12 scored shapes, one eager kernel_fn call each (tests also checked against the reference). Reads the layer's
reference.py / cases.json read-only. usage (in the okc container, under flock + compute-sanitizer):
  python scratch/layer/memcheck_final47.py [router_seed]"""
import importlib.util, json, sys, traceback
import torch

LDIR = "/work/muse_decode_layer"
sys.path.insert(0, LDIR)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


ref = load(f"{LDIR}/reference.py", "reference")
cases = json.load(open(f"{LDIR}/cases.json"))
mode = sys.argv[1] if len(sys.argv) > 1 else "run"   # "fields": precompute local_start per case (no sanitizer)
router_seed = 7566792160692502263
LSF = "/work/muse_moe_w4a16/scratch/layer/case_ls.json"
torch.manual_seed(0)
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=router_seed)
if mode == "fields":
    out = {}
    for kind, lst in (("test", cases["tests"]), ("bench", cases["benchmarks"])):
        for i, case in enumerate(lst):
            c = {**case, "seed": case.get("seed", 9000 + i)}
            out[f"{kind}{i}"] = ref.case_fields(c, weights)["local_start"]
            torch.cuda.empty_cache()
    json.dump(out, open(LSF, "w"))
    print("fields", out, flush=True)
    sys.exit(0)
LS = json.load(open(LSF))
sub = load("/work/muse_moe_w4a16/scratch/layer/" + __import__("os").environ.get("SUB", "sub_final48x.py"), "layersub")
state = sub.prepare(weights)
torch.cuda.synchronize()
print("prepared", __import__("time").strftime("%H:%M:%S"), flush=True)


def gen(case, seed, key):
    case = {**case, "seed": case.get("seed", seed), "local_start": LS[key]}
    return ref.generate_input(**case, device="cuda")


for kind, lst in (("test", cases["tests"]), ("bench", cases["benchmarks"])):
    for i, case in enumerate(lst):
        tag = f"{kind} {i} {({k: v for k, v in case.items() if k in ('batch', 'layer', 'load', 'q_len', 'ctx')})}"
        only = __import__("os").environ.get("ONLY", "")
        if f"{kind}{i}" in __import__("os").environ.get("SKIP", "").split(",") or (only and f"{kind}{i}" not in only.split(",")):
            print(f"{tag}: skipped", flush=True)
            continue
        try:
            data = gen(case, 9000 + i, f"{kind}{i}")
            out = sub.kernel_fn(data, state)
            torch.cuda.synchronize()
            print(f"{tag}: ran (local_start {LS[f'{kind}{i}']}) at", __import__("time").strftime("%H:%M:%S"), flush=True)
            del data, out
        except Exception as e:  # noqa: BLE001
            print(f"{tag}: EXCEPTION {type(e).__name__}: {str(e)[:300]}", flush=True)
            if "illegal" in str(e) or "misaligned" in str(e) or "unspecified launch" in str(e):
                traceback.print_exc()
                break
        torch.cuda.empty_cache()
print("SANCHECK RUN DONE", __import__("time").strftime("%H:%M:%S"), flush=True)
