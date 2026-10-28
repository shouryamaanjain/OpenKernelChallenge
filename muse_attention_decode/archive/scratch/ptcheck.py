import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
cases = json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"]
case = {k: v for k, v in cases[3].items() if k not in ("load", "weight")}
seed = case.pop("seed")
d = ref.generate_input(**case, seed=seed, device="cuda")
pt = d["page_table"].cpu()
r = pt[0, :20].tolist(); print("first rows", r)
row = pt[0, :70000].long()
diff = (row[1:] - row[:-1]).abs().float()
print("median |delta| consecutive", diff.median().item(), "total", d["k_cache"].shape[0])
# within a 5376 chunk, bucket by >> sh, check position-order vs address correlation within buckets
tp = d["k_cache"].shape[0]; sh = 0
while (tp >> sh) >= 32: sh += 1
seg = row[:5376]; b = seg >> sh
idx = torch.sort(b, stable=True).indices
srt = seg[idx]
dd = (srt[1:] - srt[:-1]).abs().float()
print("sh", sh, "buckets", (tp >> sh) + 1, "median |delta| within sorted", dd.median().item())
