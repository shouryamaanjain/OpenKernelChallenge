"""Turn a RIG_DUMP_STATE state-dict dump into checkpoint naming for the real loader.

    python real_ckpt_fix.py <dir>
The Muse loader wants q_proj / k_proj / v_proj / gate_proj as separate checkpoint tensors and
stacks them into the fused qkv_proj parameter itself; the dump has the fused parameter.
"""
import json
import os
import sys

from safetensors.torch import load_file, save_file

d = sys.argv[1]
cfg = json.load(open(os.path.join(d, "config.json")))
t = cfg.get("text_config", cfg)
q = t["num_attention_heads"] * t["head_dim"]
kv = t["num_key_value_heads"] * t["head_dim"]
idx_path = os.path.join(d, "model.safetensors.index.json")
idx = json.load(open(idx_path))
wm = {}
for shard in sorted(set(idx["weight_map"].values())):
    path = os.path.join(d, shard)
    tensors = load_file(path)
    out = {}
    for k, v in tensors.items():
        if k.endswith(".self_attn.qkv_proj.weight"):
            assert v.shape[0] == 2 * q + 2 * kv, (k, v.shape, q, kv)
            base = k[: -len("qkv_proj.weight")]
            out[base + "q_proj.weight"] = v[:q].contiguous()
            out[base + "k_proj.weight"] = v[q : q + kv].contiguous()
            out[base + "v_proj.weight"] = v[q + kv : q + 2 * kv].contiguous()
            out[base + "gate_proj.weight"] = v[q + 2 * kv :].contiguous()
        else:
            out[k] = v
    save_file(out, path)
    for k in out:
        wm[k] = shard
    print(shard, len(tensors), "->", len(out), "tensors")
idx["weight_map"] = wm
json.dump(idx, open(idx_path, "w"), indent=1)
