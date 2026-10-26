"""Per-CTA moe_kernel trace (MOE_TRACE build) of one cold replay: phase times relative to the earliest CTA start."""
import json, os, sys
import torch
sys.path.insert(0, "/work/harness")
from run import Impl, capture, flush_l2, gen, load_module, gpu_lock  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
_g = ref.generate_weights
ref.generate_weights = lambda seed, device="cuda", router_seed=None: _g(seed, device=device, router_seed=7566792160692502263)
cases = json.load(open(os.path.join(pdir, "cases.json")))
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
impl = Impl(os.path.abspath(sys.argv[1]), "impl", weights)
lock = gpu_lock(); lock.__enter__()
for ci in [int(x) for x in sys.argv[2].split(",")]:
    case = cases["benchmarks"][ci]
    data = gen(ref, case, weights, seed=case.get("seed", 1))
    g, _ = capture(impl, data)
    for _ in range(3): g.replay()
    torch.cuda.synchronize()
    mod = impl.mod._moe_mod()
    for rep in range(3):
        (torch.cuda._sleep(200000) if os.environ.get('NOFLUSH') else flush_l2()); g.replay(); torch.cuda.synchronize()
    t = mod.get_trace().cpu().view(132, 128).double()
    t0 = t[:, 0].min()
    r = (t - t0) / 1000.0
    print("case", ci, case["load"], case["layer"])
    names = {0: "start", 100: "side_pdl_ok", 101: "side_esc_done", 103: "side_flush0_seen", 102: "side_C_RT_rel", 111: "phaseP_start", 112: "phaseP_cons_done", 113: "phaseP_side_done", 114: "C_P_acq", 115: "C_PN_acq", 116: "C_RT_acq", 117: "C_ROUTE_acq", 119: "fzs_set", 118: "dry_done", 1: "sched_built", 2: "first_stage_ready", 3: "first_w2_unit",
             5: "consumer_done", 126: "combine_start", 127: "combine_bar", 6: "combine_done", 7: "end"}
    for k, n in names.items():
        col = r[:, k]
        ok = t[:, k] > 0
        if ok.sum() == 0: continue
        c = col[ok]
        print(f"  {n:18s} min {c.min():7.2f}  med {c.median():7.2f}  max {c.max():7.2f} us  (n={int(ok.sum())})")
