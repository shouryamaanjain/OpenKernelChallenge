#!/usr/bin/env python3
"""Reload recorded turns and check their internal consistency (stage C). Run inside okc-real:
    python -I /work/serving/rig/real/verify_record.py /nvme/records/<run>[/<conv>[/<turn>]] [--model /nvme/muse]

Checks per turn: manifest shapes == tensor shapes; prompt tail ids == last prompt ids; positions
contiguous (tail ends at prompt_len-1, gen rows at prompt_len .. prompt_len+out-2); gen input ids ==
output_ids[:-1]; expert ids in [0,256), 8 distinct per token per layer; hidden finite and non-zero;
the tap hidden states at the last prompt position differ across taps (not one tensor written 5 times).
With --model, also detokenizes the reply and, if driver.json exists, compares it with the API reply.
"""

import argparse
import glob
import json
import os
import sys

import torch
from safetensors.torch import load_file


def check_turn(d, tok=None):
    man = json.load(open(os.path.join(d, "manifest.json")))
    t = load_file(os.path.join(d, "record.safetensors"))
    errs = []
    for k, meta in man["tensors"].items():
        if list(t[k].shape) != meta["shape"]:
            errs.append(f"{k} shape {list(t[k].shape)} != manifest {meta['shape']}")
    P, O = t["prompt_ids"].numel(), t["output_ids"].numel()
    n = t["prompt_tail_positions"].numel()
    if not torch.equal(t["prompt_tail_input_ids"], t["prompt_ids"][P - n:]):
        errs.append("prompt tail ids != last prompt ids")
    if n and not torch.equal(t["prompt_tail_positions"], torch.arange(P - n, P, dtype=torch.int32)):
        errs.append("prompt tail positions not contiguous / not ending at prompt_len-1")
    m = t["gen_positions"].numel()
    if m != O - 1:
        errs.append(f"gen rows {m} != output_len-1 = {O - 1}")
    if m and not torch.equal(t["gen_positions"], torch.arange(P, P + m, dtype=torch.int32)):
        errs.append("gen positions not contiguous from prompt_len")
    if not torch.equal(t["gen_input_ids"], t["output_ids"][:m]):
        errs.append("gen input ids != output_ids[:-1]")
    for k in ("prompt_tail_experts", "gen_experts"):
        e = t[k]
        if e.numel():
            if int(e.min()) < 0 or int(e.max()) > 255:
                errs.append(f"{k} out of range [{int(e.min())}, {int(e.max())}]")
            s, _ = e.sort(dim=-1)
            if bool((s[..., 1:] == s[..., :-1]).any()):
                errs.append(f"{k} has duplicate ids within a token/layer")
    for k in ("prompt_tail_hidden", "gen_hidden"):
        h = t[k].float()
        if h.numel():
            if not bool(torch.isfinite(h).all()):
                errs.append(f"{k} has non-finite values")
            if float(h.abs().mean()) == 0:
                errs.append(f"{k} is all zero")
    if n:
        last = t["prompt_tail_hidden"][-1].float()
        if any(torch.equal(last[i], last[j]) for i in range(5) for j in range(i + 1, 5)):
            errs.append("two tap layers identical at the last prompt position")
    info = {
        "turn": d, "prompt_len": P, "output_len": O, "tail_rows": n, "gen_rows": m,
        "hidden_rms_per_tap(last prompt pos)": [round(float(x), 3) for x in t["prompt_tail_hidden"][-1].float().pow(2).mean(-1).sqrt()] if n else None,
        "decode_s_mean": round(sum(man["decode_s_per_step"]) / max(1, len(man["decode_s_per_step"])), 2),
        "prefill_chunks_tokens_s": man["prefill_chunks_tokens_s"],
        "errors": errs,
    }
    if tok is not None:
        text = tok.decode(t["output_ids"].tolist())
        info["reply_head"] = text[:160]
        dj = os.path.join(d, "driver.json")
        if os.path.exists(dj):
            r = json.load(open(dj))["reply"]
            parts = [p.strip()[:80] for p in (r.get("reasoning_content"), r.get("content")) if p and p.strip()]
            # The API splits channels (reasoning / content / tool calls); each part must be in the tokens.
            info["api_reply_parts_found_in_recorded_tokens"] = all(p in text for p in parts)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    tok = None
    if args.model:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model)
    turns = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(args.path, "**", "manifest.json"), recursive=True))
    bad = 0
    for d in turns:
        info = check_turn(d, tok)
        bad += bool(info["errors"])
        print(json.dumps(info))
    print(f"{len(turns)} turns checked, {bad} with errors")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
