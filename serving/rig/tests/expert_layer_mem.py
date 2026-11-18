"""Live GPU memory of one real NVFP4 expert layer after post-load processing.

    cd /tmp && [PYTHONPATH=<tree>/python] python expert_layer_mem.py /nvme/muse [--layer 17] [--rank 3]
Builds a real MuseSpark1xFp4Experts for one EP8 rank, fills its native parameters from the
checkpoint, runs the quant method's process_weights_after_loading and lists what stays on the GPU.
"""
import argparse
import fcntl
import json

import torch

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--layer", type=int, default=17)
ap.add_argument("--rank", type=int, default=3)
args = ap.parse_args()
lock = open("/work/.gpu.lock", "w")
fcntl.flock(lock, fcntl.LOCK_EX)
from types import SimpleNamespace

import sglang
from safetensors import safe_open
from sglang.srt.layers.moe import MoeRunnerBackend
from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as M

print("sglang from", sglang.__file__)
M._resolve_moe_runner_backend = lambda: MoeRunnerBackend.MARLIN
qc = SimpleNamespace(group_size=16, use_per_token_activation=False)
with torch.device("cuda"):
    layer = M.MuseSpark1xFp4Experts(
        num_experts=256, num_local_experts=32, local_expert_offset=32 * args.rank, hidden_size=4096,
        intermediate_size=4096, top_k=8, quant_config=qc, params_dtype=torch.bfloat16)
layer = layer.cuda()
print("use_experts_kernel:", getattr(layer, "use_experts_kernel", None))
idx = json.load(open(f"{args.ckpt}/model.safetensors.index.json"))["weight_map"]
pre = f"model.language_model.layers.{args.layer}.mlp.experts."
lo = 32 * args.rank
for name, p in list(layer.named_parameters()):
    with safe_open(f"{args.ckpt}/{idx[pre + name]}", "pt") as f:
        t = f.get_tensor(pre + name)
    p.data.copy_(t[lo : lo + 32].to(p.dtype))
torch.cuda.synchronize()


def report(tag):
    live = torch.cuda.memory_allocated() / 2**20
    res = torch.cuda.memory_reserved() / 2**20
    print(f"{tag}: allocated {live:.1f} MiB, reserved {res:.1f} MiB")
    for name, t in list(layer._parameters.items()) + list(layer._buffers.items()) + [
            (k, v) for k, v in vars(layer).items() if isinstance(v, torch.Tensor)]:
        if t is not None and t.is_cuda and t.numel() * t.element_size() > (1 << 20):
            print(f"    {name:32s} {str(tuple(t.shape)):24s} {str(t.dtype):22s} {t.numel() * t.element_size() / 2**20:8.1f} MiB")


report("after load")
layer.quant_method.process_weights_after_loading(layer)
torch.cuda.synchronize()
report("after process_weights_after_loading")
