import sys, importlib, torch
sys.path.insert(0, "/work/harness")
import run as H
for prob, seed in (("muse_attention_decode", 612), ("muse_decode_layer", 812)):
    sys.path.insert(0, f"/work/{prob}")
    for m in ("checks", "nvfp4"):
        sys.modules.pop(m, None)
    ref = H.load_module(f"/work/{prob}/reference.py", "ref_" + prob)
    cases = __import__("json").load(open(f"/work/{prob}/cases.json"))["benchmarks"]
    case = [c for c in cases if c.get("q_len") == 8 and c.get("batch") == 32 and c.get("layer") == "full"][0]
    try:
        if prob == "muse_decode_layer":
            w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
            data = H.gen(ref, case, w, seed=case.get("seed", 1))
        else:
            data = H.gen(ref, case, None, seed=case.get("seed", 1)) if "weights" not in H.gen.__code__.co_varnames[:3] else H.gen(ref, case, None, seed=case.get("seed", 1))
        sl = data["seq_lens"]
        print(prob, "seed", case["seed"], "sum", int(sl.sum()), "mean", float(sl.float().mean()), "kv pages", tuple(data["k_cache"].shape))
    except Exception as e:
        import traceback; traceback.print_exc()
    sys.path.pop(0)
