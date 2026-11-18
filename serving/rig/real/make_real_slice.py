#!/usr/bin/env python3
"""Build a small real-weight Muse model for functional tests on one GPU (rig-only).

    python -I /work/serving/rig/real/make_real_slice.py --layers 1-5 --experts 64 \
        --config /work/serving/rig/models/muse-L5-none --out /work/serving/rig/models/muse-L5-real64
Takes the given consecutive layers of the real checkpoint (/nvme/muse) renamed to 0..N-1, keeps the first
--experts experts of every layer (router rows, score bias and expert stacks), and copies every tensor that
is not a decoder layer. Config and tokenizer files come from --config (a rig model dir with the same
depth), with num_local_experts set to --experts. The result is not the real model, but its weights are
real and well conditioned, unlike the dummy weights, so numeric comparisons between launches mean something.
"""
import argparse
import glob
import json
import os
import re
import shutil

from safetensors import safe_open
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="/nvme/muse")
ap.add_argument("--layers", default="1-5")
ap.add_argument("--experts", type=int, default=64)
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
lo, hi = (int(v) for v in args.layers.split("-"))
os.makedirs(args.out, exist_ok=True)
for f in os.listdir(args.config):
    if not f.endswith(".safetensors") and f != "model.safetensors.index.json":
        src = os.path.join(args.config, f)
        (shutil.copytree if os.path.isdir(src) else shutil.copy)(src, os.path.join(args.out, f), **({"dirs_exist_ok": True} if os.path.isdir(src) else {}))
cfg_path = os.path.join(args.out, "config.json")
cfg = json.load(open(cfg_path))


def set_experts(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "num_local_experts":
                o[k] = args.experts
            else:
                set_experts(v)


set_experts(cfg)
json.dump(cfg, open(cfg_path, "w"), indent=2)
layer_re = re.compile(r"^(model\.language_model\.layers\.)(\d+)(\..*)$")
expert_re = re.compile(r"\.mlp\.(gate\.|experts\.(?!post_expert_norm\.))")
weight_map, shard, shard_bytes, n_shard, kept = {}, {}, 0, 0, 0


def flush():
    global shard, shard_bytes, n_shard
    if shard:
        n_shard += 1
        name = f"model-{n_shard:05d}.safetensors"
        save_file(shard, os.path.join(args.out, name))
        weight_map.update({k: name for k in shard})
        shard, shard_bytes = {}, 0


for path in sorted(glob.glob(os.path.join(args.src, "*.safetensors"))):
    with safe_open(path, "pt") as st:
        for key in st.keys():
            m = layer_re.match(key)
            name = key
            if m:
                li = int(m.group(2))
                if not lo <= li <= hi:
                    continue
                name = f"{m.group(1)}{li - lo}{m.group(3)}"
            t = st.get_tensor(key)
            if m and expert_re.search(key) and t.shape[0] > args.experts:
                t = t[: args.experts].contiguous()
            shard[name] = t
            shard_bytes += t.numel() * t.element_size()
            kept += 1
            if shard_bytes > 4 << 30:
                flush()
flush()
json.dump({"metadata": {"format": "pt"}, "weight_map": weight_map}, open(os.path.join(args.out, "model.safetensors.index.json"), "w"))
print(f"kept {kept} tensors in {n_shard} shards -> {args.out}")
