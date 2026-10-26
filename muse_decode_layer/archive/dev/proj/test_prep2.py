import sys, importlib.util, torch
sys.path.insert(0, "/work/muse_decode_layer")
spec = importlib.util.spec_from_file_location("lay", "/work/muse_decode_layer/sub_v117.py"); lay = importlib.util.module_from_spec(spec); spec.loader.exec_module(lay)
import reference as R
dev = "cuda"
W = R.generate_weights(0, device=dev)
w = W["qkv_gate"].contiguous()
st0 = {}
lay._pj_prepare(st0, w)
lay._proj_mod()
x = torch.randn(1, 8192, device=dev).to(torch.bfloat16)
ref = x.double() @ w.double().t()
def run(st, ch, tag):
    out = torch.full((1, 2304), 7.0, device=dev, dtype=torch.bfloat16)
    lay._pj_run(st, ch, x, out); torch.cuda.synchronize()
    print(tag, ch, float((out.double() - ref).norm() / ref.norm()), "frac unchanged", float((out == 7.0).float().mean()), flush=True)
run(st0, ("sk16", 8, 2, 4, 16), "before prepare")
lay._pj_tune = lambda st, w: None
st = lay.prepare(W)
run(st0, ("sk16", 8, 2, 4, 16), "after prepare, st0")
run(st, ("sk16", 8, 2, 4, 16), "after prepare, st")
print("units equal", torch.equal(st0["pj_units"], st["pj_units"]), "plan equal", torch.equal(st0["pj_plans"][("sk16", 8, 2, 4, 16)], st["pj_plans"][("sk16", 8, 2, 4, 16)]))
for k in ("pj_base", "pj_KB", "pj_S", "pj_nsm"):
    print(k, repr(st0[k]), repr(st[k]), type(st0[k]), type(st[k]))
for k in ("pj_units",):
    print(k, st0[k].dtype, st[k].dtype, st0[k].stride(), st[k].stride(), st0[k].data_ptr() % 256, st[k].data_ptr() % 256)
pk = ("sk16", 8, 2, 4, 16)
print("plan", st0["pj_plans"][pk].dtype, st[pk[0] and "pj_plans"][pk].dtype, st0["pj_plans"][pk].shape, st["pj_plans"][pk].stride(), st["pj_plans"][pk].data_ptr() % 256)
pk = ("sk16", 8, 2, 4, 16)
mix = dict(st); mix["pj_plans"] = st0["pj_plans"]
run(mix, pk, "st units + st0 plan")
mix = dict(st0); mix["pj_plans"] = st["pj_plans"]
run(mix, pk, "st0 units + st plan")
pl = st["pj_plans"][pk].clone()
mix = dict(st); mix["pj_plans"] = {pk: pl}
run(mix, pk, "st units + cloned st plan")
print("plan ptr", hex(st["pj_plans"][pk].data_ptr()), hex(st0["pj_plans"][pk].data_ptr()), "units ptr", hex(st["pj_units"].data_ptr()), hex(st0["pj_units"].data_ptr()))
