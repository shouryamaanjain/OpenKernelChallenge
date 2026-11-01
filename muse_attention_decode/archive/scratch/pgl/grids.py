# print the (K, C, chunk) kernel_fn passes to the module for every benchmark case (no timing)
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
mod = impl._module()
class Wrap:
    def __getattr__(self, n):
        f = getattr(mod, n)
        def g(*a):
            if n == "run":
                B, L, Hq, Hkv, psh, win, rope, K, C, chunk, ptp = a[12:23]
                print(f"   run B={B} L={L} K={K} C={C} chunk={chunk} grid=({C}, {K * (Hkv // 2) * B}) ptp={ptp:#x}")
            elif n.startswith("run_lean"):
                print(f"   {n}")
            return f(*a)
        return g
impl._module = lambda: Wrap()
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
for i, c in enumerate(cases):
    case = {k: v for k, v in c.items() if k not in ("load", "weight")}
    seed = case.pop("seed")
    data = ref.generate_input(**case, seed=seed, device="cuda")
    print(i, c["load"], c["layer"], "max_pages", data["page_table"].shape[1])
    impl.kernel_fn(data); torch.cuda.synchronize()
