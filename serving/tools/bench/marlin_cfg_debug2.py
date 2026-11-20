"""Debug: are the bench layer's Marlin expert outputs non-zero? Inspect scales."""
import sys
import torch
sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B

B.hold_gpu_lock()
layer, post, pre = B.build_layer(32, 256, 4096, 4096, torch.bfloat16, 0)
for n in ("w13_weight", "w13_weight_scale", "w13_weight_scale_2", "w2_weight", "w2_weight_scale", "w2_weight_scale_2"):
    t = getattr(layer, n)
    tf = t.float() if t.dtype not in (torch.int32, torch.uint8, torch.int8) else t.view(torch.uint8).float()
    print(f"{n:20s} {str(t.dtype):16s} {tuple(t.shape)} absmax={float(tf.abs().max()):.4g} frac_nonzero={float((tf != 0).float().mean()):.3f}"
          + (f" first={t.view(-1)[:4].tolist()}" if t.numel() < 1000 else ""))
with torch.inference_mode():
    for tokens in (16, 256):
        gen = torch.Generator().manual_seed(tokens)
        x = torch.randn((tokens, 4096), device="cuda", dtype=torch.bfloat16) / 20
        ids = B.make_routes(tokens, 8, 256, 0.0, gen)
        w = torch.rand((tokens, 8), device="cuda") + 0.1
        exp, local = layer._marlin_expert_outputs(pre(x), w, ids)
        act = local >= 0
        e = exp[act].float()
        out = layer._forward_marlin(x, w, ids, post, pre_expert_norm=pre)
        print(f"T={tokens}: expert outputs on active routes absmax={float(e.abs().max()):.4g} frac_nonzero={float((e != 0).float().mean()):.3f}; "
              f"_forward_marlin out absmax={float(out.float().abs().max()):.4g} frac_nonzero={float((out != 0).float().mean()):.3f}")
