# reproduce the lab hang: J12 (b32) graphs, then the first layer case (b8); prod path or lab variants
import sys, time, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', 'sub_alab1.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub._alab_orig_prepare(w); torch.cuda.synchronize()
own = st["own"]
mode = sys.argv[1]
seq = [("J", 12, sub._alab_judge_inputs(12, 63002)), ("L", 8, sub._alab_layer_inputs(8, [4, 3, 3, 2, 1, 1], 70001))]
for kind, bs, d in seq:
    if mode == "prod":
        fn = lambda d=d: sub._own_kernel_fn(d, own)
    else:
        m = sub._alab_build(mode, dict(sub._ALAB_VARIANTS)[mode], 8 if bs <= 8 else 32)
        def fn(d=d, m=m, bs=bs):
            o = torch.empty((bs, 4096), dtype=torch.bfloat16, device="cuda")
            m.moe_forward(d["hidden_states"], d["topk_ids"], d["topk_weights"], 0, own["w1"], own["w2"], own["gs1"], own["gs2"],
                          own["postw"], own["inter"], own["zbuf"], o, own["ctrl"], own["xp"], own["ip"], own["prevr"], own["grid"], sub.RR)
            return o
    print(kind, bs, "eager", flush=True)
    for _ in range(2):
        fn(); torch.cuda.synchronize()
    print(kind, bs, "capture", flush=True)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for r in range(5):
        g.replay(); torch.cuda.synchronize()
    print(kind, bs, "replays ok", flush=True)
