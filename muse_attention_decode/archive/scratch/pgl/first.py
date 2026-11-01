import sys, json, importlib.util, torch, time
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
impl.G3_SPIN = True
case = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][7].items() if k not in ("load", "weight")}
seed = case.pop("seed")
for rep in range(3):
    data = ref.generate_input(**case, seed=seed + rep, device="cuda")
    torch.cuda.synchronize(); t = time.time()
    out = impl.kernel_fn(data); torch.cuda.synchronize()
    dt = time.time() - t
    sk = [k for k in impl._bufs if k[0] == "spin"]
    buf = impl._bufs[sk[0]].view(torch.int32) if sk else None
    print(rep, f"{dt*1e3:.1f} ms", "nan" if torch.isnan(out.float()).any().item() else "ok",
          "unwritten slots after:", int((buf == -1).sum().item()) if buf is not None else None, "of", buf.numel() if buf is not None else None, flush=True)
idx = (buf != -1).nonzero().flatten()
K, H, R, W = 15, 2, 64, 68
kc = idx // (H * R * W); rem = idx % (H * R * W); h = rem // (R * W); rem2 = rem % (R * W); row = rem2 // W; w = rem2 % W
import collections
print("kc", collections.Counter(kc.tolist()))
print("head", collections.Counter(h.tolist()))
print("rows", sorted(collections.Counter(row.tolist()).items())[:20])
print("words", sorted(collections.Counter(w.tolist()).items())[:70])
