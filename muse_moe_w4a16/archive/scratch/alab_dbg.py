import sys, time, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', 'sub_alab1.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub._alab_orig_prepare(w); torch.cuda.synchronize()
mode = sys.argv[1]
for i, (bs, c) in enumerate(sub._ALAB_LAYER):
    d = sub._alab_layer_inputs(bs, c, 70001 + i)
    print("case", i, bs, c, d["topk_ids"].tolist()[:2], flush=True)
    d["config"] = {"bs": bs, "d_hidden": 4096, "d_expert": 4096, "n_experts": 256, "local_start": 0, "local_count": 32, "top_k": 8, "sharding": "ep8"}
    if mode == "prod":
        o = sub._own_kernel_fn(d, st["own"])
    else:
        m = sub._alab_build(mode, dict(sub._ALAB_VARIANTS)[mode], 8 if bs <= 8 else 32)
        own = st["own"]
        o = torch.empty((bs, 4096), dtype=torch.bfloat16, device="cuda")
        m.moe_forward(d["hidden_states"], d["topk_ids"], d["topk_weights"], 0, own["w1"], own["w2"], own["gs1"], own["gs2"],
                      own["postw"], own["inter"], own["zbuf"], o, own["ctrl"], own["xp"], own["ip"], own["prevr"], own["grid"], sub.RR)
    torch.cuda.synchronize()
    print("  done", ref.check_implementation(d, o, w), flush=True)
