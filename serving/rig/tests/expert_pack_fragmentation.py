"""Does packing several expert layers in a row pin allocator segments?

    cd /tmp && PYTHONPATH=<tree>/python python expert_pack_fragmentation.py [--layers 4] [--hold-refs]
Mimics the real loader: every layer's native NVFP4 parameters exist first; then each layer is
post-processed in turn. With --hold-refs the natives stay referenced until after the layer's
process_weights_after_loading returns (what the loader's staging context does). Prints allocated
vs reserved memory after a final empty_cache: reserved - allocated is what got pinned.
"""
import argparse
import fcntl
from types import SimpleNamespace

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--hold-refs", action="store_true")
args = ap.parse_args()
lock = open("/work/.gpu.lock", "w")
fcntl.flock(lock, fcntl.LOCK_EX)
import sglang
from sglang.srt.layers.moe import MoeRunnerBackend
from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as M

print("sglang from", sglang.__file__)
M._resolve_moe_runner_backend = lambda: MoeRunnerBackend.MARLIN
qc = SimpleNamespace(group_size=16, use_per_token_activation=False)
layers = []
for i in range(args.layers):
    with torch.device("cuda"):
        layer = M.MuseSpark1xFp4Experts(
            num_experts=256, num_local_experts=32, local_expert_offset=0, hidden_size=4096,
            intermediate_size=4096, top_k=8, quant_config=qc, params_dtype=torch.bfloat16).cuda()
    for name, p in layer.named_parameters():
        if p.dtype == torch.uint8:
            p.data.random_(0, 256)
        elif p.dtype == torch.float8_e4m3fn:
            p.data.copy_((torch.rand(p.shape, device="cuda") * 100 + 1).to(p.dtype))
        else:
            p.data.fill_(1e-5)
    layers.append(layer)
torch.cuda.synchronize()
torch.cuda.empty_cache()
mib = 2**20
print(f"natives loaded: allocated {torch.cuda.memory_allocated() / mib:.0f} MiB, reserved {torch.cuda.memory_reserved() / mib:.0f} MiB")
for layer in layers:
    held = list(layer.parameters()) if args.hold_refs else None
    layer.quant_method.process_weights_after_loading(layer)
    del held
torch.cuda.synchronize()
torch.cuda.empty_cache()
a, r = torch.cuda.memory_allocated() / mib, torch.cuda.memory_reserved() / mib
print(f"after processing {args.layers} layers (hold_refs={args.hold_refs}): allocated {a:.0f} MiB, reserved {r:.0f} MiB, pinned {r - a:.0f} MiB = {(r - a) / max(args.layers - 1, 1):.0f} MiB per layer after the first")
