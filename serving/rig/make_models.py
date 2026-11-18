#!/usr/bin/env python3
"""Build shallow Muse Spark Open + DFlash2 model directories for dummy-weight runs.

Stdlib only (runs on the host). Reads the real HF metadata from rig/hf/{target,draft}
(fetched with `hf download --exclude "*.safetensors"`) and writes

  rig/models/muse-L{N}[-{bf16}]/   target: config.json (text_config cut to N layers,
                                    quant excludes adjusted), tokenizer/chat template/
                                    processor files symlinked from rig/hf/target
  rig/models/dflash-L{N}/          drafter: config.json with dflash_config.target_layer_ids
                                    remapped onto the N-layer target

Widths (hidden 8192, 128 heads, 16 KV heads, 256 experts, ...) are untouched.

--bf16 controls which target layers keep BF16 (non-NVFP4) experts:
  first       layers.0. only            (default; the real model has layers 0 and 61)
  first-last  layers.0. and layers.{N-1}.
  none        all layers NVFP4 (saves ~2.4 GB/rank at TP8 per BF16 layer avoided)
"""

import argparse
import json
import os
import shutil

RIG = os.path.dirname(os.path.abspath(__file__))
HF = os.path.join(RIG, "hf")
REAL_TARGET_LAYER_IDS = [1, 16, 30, 44, 59]
REAL_NUM_LAYERS = 62
TOKENIZER_FILES = [
    "chat_template.jinja",
    "generation_config.json",
    "l4_200k_base",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]


def remap_target_layer_ids(n):
    ids = [round(i * (n - 1) / (REAL_NUM_LAYERS - 1)) for i in REAL_TARGET_LAYER_IDS]
    if len(set(ids)) != len(ids):
        raise SystemExit(
            f"{n} target layers cannot host {len(ids)} distinct DFlash taps: {ids}"
        )
    return ids


def excludes_for(n, bf16):
    base = ["self_attn", "lm_head"]
    if bf16 == "first":
        layers = [0]
    elif bf16 == "first-last":
        layers = sorted({0, n - 1})
    elif bf16 == "none":
        layers = []
    else:
        raise SystemExit(f"bad --bf16 {bf16}")
    return [f"layers.{i}." for i in layers] + base


def build(n, bf16, out_root):
    tdir = os.path.join(out_root, f"muse-L{n}" + ("" if bf16 == "first" else f"-{bf16}"))
    ddir = os.path.join(out_root, f"dflash-L{n}")
    os.makedirs(tdir, exist_ok=True)

    cfg = json.load(open(os.path.join(HF, "target", "config.json")))
    tc = cfg["text_config"]
    assert tc["num_hidden_layers"] == REAL_NUM_LAYERS
    tc["num_hidden_layers"] = n
    for key in ("layer_types", "mlp_layer_types", "layer_rope_theta"):
        tc[key] = tc[key][:n]
    excludes = excludes_for(n, bf16)
    qc = cfg["quantization_config"]
    qc["exclude_modules"] = excludes
    # SGLang also honours the per-module list; in the real checkpoint it names
    # layers.{0,61}.mlp.experts. Keep exactly the BF16 layers chosen here.
    bf16_layers = [int(e.split(".")[1]) for e in excludes if e.startswith("layers.")]
    prefix = "model.language_model.layers."
    keep = []
    for m in qc["modules_to_not_convert"]:
        if m.startswith(prefix):
            layer = int(m[len(prefix):].split(".")[0])
            if layer >= n or (m.endswith(".mlp.experts") and layer not in bf16_layers):
                continue
        keep.append(m)
    for layer in bf16_layers:
        name = f"{prefix}{layer}.mlp.experts"
        if name not in keep:
            keep.append(name)
    qc["modules_to_not_convert"] = keep
    json.dump(cfg, open(os.path.join(tdir, "config.json"), "w"), indent=2)

    q = json.load(open(os.path.join(HF, "target", "hf_quant_config.json")))
    q["quantization"]["exclude_modules"] = excludes
    json.dump(q, open(os.path.join(tdir, "hf_quant_config.json"), "w"), indent=2)

    for f in TOKENIZER_FILES:
        dst = os.path.join(tdir, f)
        if os.path.lexists(dst):
            os.remove(dst)
        # Relative link: valid on the host and inside the container (/work/...).
        os.symlink(os.path.relpath(os.path.join(HF, "target", f), tdir), dst)

    d = json.load(open(os.path.join(HF, "draft", "config.json")))
    try:
        ids = remap_target_layer_ids(n)
    except SystemExit as e:
        print(f"target  {tdir}  layers={n} excludes={excludes}  (no drafter: {e})")
        return
    d["dflash_config"]["target_layer_ids"] = ids
    d["num_target_layers"] = n
    os.makedirs(ddir, exist_ok=True)
    json.dump(d, open(os.path.join(ddir, "config.json"), "w"), indent=2)

    print(f"target  {tdir}  layers={n} types={''.join('F' if t == 'full_attention' else 's' for t in tc['layer_types'])} excludes={excludes}")
    print(f"drafter {ddir}  target_layer_ids={ids}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layers", type=int, nargs="+")
    ap.add_argument("--bf16", default="first", choices=["first", "first-last", "none"])
    ap.add_argument("--out", default=os.path.join(RIG, "models"))
    a = ap.parse_args()
    for n in a.layers:
        build(n, a.bf16, a.out)


if __name__ == "__main__":
    main()
