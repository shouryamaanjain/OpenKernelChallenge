# stress: many seeds on the given benchmark cases, print only failures + a summary; argv: impl cases nseeds
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
benches = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
cases = [int(x) for x in sys.argv[2].split(",")]; n = int(sys.argv[3])
fails = 0; tot = 0
for i in cases:
    case = {k: v for k, v in benches[i].items() if k not in ("load", "weight")}
    seed0 = case.pop("seed")
    for r in range(n):
        data = ref.generate_input(**case, seed=seed0 + 1000 + r, device="cuda")
        for rep in range(2):   # the same inputs twice (a race would differ)
            out = impl.kernel_fn(data); torch.cuda.synchronize()
            ok, msg = ref.check_implementation(data, ref.collect(data, out))
            tot += 1
            if not ok:
                fails += 1
                print("FAIL case", i, "seed", seed0 + 1000 + r, "rep", rep, msg[:160], flush=True)
print(f"{sys.argv[1].split('/')[-1]}: {fails} fails / {tot}", flush=True)
