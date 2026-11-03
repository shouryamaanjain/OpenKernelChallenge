# one variant alone through the lab's case sequence (graphs, 40 replays each): does it deadlock by itself?
import sys, time, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', 'sub_alab1.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub._alab_orig_prepare(w); torch.cuda.synchronize()
own = st["own"]
flags = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] else []
tag = sys.argv[1]
mods = {b: sub._alab_build(tag, flags, b) for b in (8, 32)}
cases = [("J", bs, s, sub._alab_judge_inputs(bs, s)) for bs, s in sub._ALAB_JUDGE] + \
        [("L", bs, i, sub._alab_layer_inputs(bs, c, 70001 + i)) for i, (bs, c) in enumerate(sub._ALAB_LAYER)]
for kind, bs, s, d in cases:
    m = mods[8 if bs <= 8 else 32]
    def fn(d=d, m=m, bs=bs):
        o = torch.empty((bs, 4096), dtype=torch.bfloat16, device="cuda")
        m.moe_forward(d["hidden_states"], d["topk_ids"], d["topk_weights"], 0, own["w1"], own["w2"], own["gs1"], own["gs2"],
                      own["postw"], own["inter"], own["zbuf"], o, own["ctrl"], own["xp"], own["ip"], own["prevr"], own["grid"], sub.RR)
        return o
    for _ in range(2):
        fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for r in range(40):
        g.replay()
    torch.cuda.synchronize()
    print(f"{tag} {kind}{bs} s{s} ok", flush=True)
print(f"{tag} ALL OK", flush=True)
