import json, sys, torch
sys.path.insert(0, "/work/muse_decode_layer")
import reference as ref
RS = 7566792160692502263
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
for c in cases:
    ls = ref.case_fields(c, w)["local_start"]
    d = ref.generate_input(**{**c, "local_start": ls})
    f = ref.ref_front(d, w)
    ids = f["biased"].topk(8, dim=-1).indices
    loc = (ids - ls) % 256
    m = loc < 32
    routes = int(m.sum())
    cnt = torch.bincount(loc[m].flatten(), minlength=32)
    distinct = int((cnt > 0).sum())
    T = ids.shape[0]
    print(f"T={T:4d} {c['layer']:8s} routes={routes:4d} distinct={distinct:2d} max={int(cnt.max())} counts={sorted(cnt[cnt>0].tolist(), reverse=True)}")
