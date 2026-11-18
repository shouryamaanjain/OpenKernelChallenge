"""Per-request recorder for the paged Muse rig (rig-only).

Active for requests whose rid is "rec::<run>::<conv>::<turn>" when RIG_RECORD_DIR is set.
Captured inside the scheduler process:
  - DFlash tap hidden states: the residual stream after decoder layers TAP_LAYERS, exactly
    what MuseSpark1xModel.forward returns as aux_hidden_states when DFLASH sets
    layers_to_capture (BF16, [tokens, 5, 8192], packed order = TAP_LAYERS);
  - routed top-8 expert ids of every MoE layer (the same topk_ids tensor the experts
    module receives), int16 [tokens, 62, 8];
for the last TAIL prompt tokens (rolling over prefill chunks) and every decode step
(the input token of decode step i is generated token i-1, so the last generated token
has no row). Written at request finish to RIG_RECORD_DIR/<run>/<conv>/<turn>/.
"""

from __future__ import annotations

import json
import os
import subprocess
import time

import torch

_taps = os.environ.get("RIG_RECORD_TAPS", "1,16,30,44,59")  # DFLASH target_layer_ids; "all" for debugging
TAP_LAYERS = list(range(62)) if _taps == "all" else [int(x) for x in _taps.split(",")]
TAIL = int(os.environ.get("RIG_RECORD_TAIL", "4096"))
NUM_LAYERS = 62
TOPK = 8


def _log(msg):
    import sys

    sys.stderr.write(f"[rig-recorder pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


class _Req:
    def __init__(self, rid):
        self.rid = rid
        self.t0 = time.time()
        self.p_pos, self.p_ids, self.p_hid, self.p_exp = [], [], [], []
        self.g_pos, self.g_ids, self.g_hid, self.g_exp = [], [], [], []
        self.prefill_chunks = []  # (n_tokens, seconds)
        self.decode_s = []

    def trim_prompt(self):
        n = sum(x.shape[0] for x in self.p_pos)
        while self.p_pos and n - self.p_pos[0].shape[0] >= TAIL:
            n -= self.p_pos[0].shape[0]
            for lst in (self.p_pos, self.p_ids, self.p_hid, self.p_exp):
                lst.pop(0)


class Recorder:
    def __init__(self, base_dir, meta):
        self.base_dir = base_dir
        self.meta = meta
        self.reqs = {}
        self.cur = None  # (req, mode, keep_from, exp_buf, t0)

    @staticmethod
    def _parse(rid):
        if not isinstance(rid, str) or not rid.startswith("rec::"):
            return None
        parts = rid.split("::")
        return parts[1:4] if len(parts) >= 4 else None

    def begin_forward(self, forward_batch):
        self.cur = None
        rids = forward_batch.rids
        if not rids or len(rids) != 1 or self._parse(rids[0]) is None:
            return
        rid = rids[0]
        req = self.reqs.setdefault(rid, _Req(rid))
        mode = forward_batch.forward_mode
        if mode.is_decode():
            kind = "decode"
        elif mode.is_extend():
            kind = "extend"
        else:
            return
        T = int(forward_batch.input_ids.shape[0])
        keep_from = max(0, T - TAIL) if kind == "extend" else 0
        pos = forward_batch.positions[keep_from:].to("cpu", torch.int32)
        ids = forward_batch.input_ids[keep_from:].to("cpu", torch.int32)
        exp = torch.full((T - keep_from, NUM_LAYERS, TOPK), -1, dtype=torch.int16)
        self.cur = [req, kind, keep_from, exp, time.perf_counter(), pos, ids, T]

    def add_routing(self, layer, ids_cpu):
        if self.cur is None:
            return
        keep_from = self.cur[2]
        self.cur[3][:, layer, :] = ids_cpu[keep_from:].to(torch.int16)

    def end_forward(self, aux):
        if self.cur is None:
            return
        req, kind, keep_from, exp, t0, pos, ids, T = self.cur
        self.cur = None
        hid = torch.cat(aux, dim=-1) if isinstance(aux, (list, tuple)) else aux
        hid = hid[keep_from:].to("cpu").view(-1, len(TAP_LAYERS), hid.shape[-1] // len(TAP_LAYERS))
        dt = time.perf_counter() - t0
        if kind == "extend":
            req.p_pos.append(pos)
            req.p_ids.append(ids)
            req.p_hid.append(hid)
            req.p_exp.append(exp)
            req.trim_prompt()
            req.prefill_chunks.append((T, round(dt, 3)))
        else:
            req.g_pos.append(pos)
            req.g_ids.append(ids)
            req.g_hid.append(hid)
            req.g_exp.append(exp)
            req.decode_s.append(round(dt, 3))

    def finish(self, sched_req):
        rid = sched_req.rid
        req = self.reqs.pop(rid, None)
        parsed = self._parse(rid)
        if req is None or parsed is None:
            return
        from safetensors.torch import save_file

        run, conv, turn = parsed
        out_dir = os.path.join(self.base_dir, run, conv, turn)
        os.makedirs(out_dir, exist_ok=True)

        def cat(lst, empty_shape, dtype):
            return torch.cat(lst) if lst else torch.empty(empty_shape, dtype=dtype)

        p_pos = cat(req.p_pos, (0,), torch.int32)
        n_tail = min(TAIL, p_pos.shape[0])
        H = 8192
        tensors = {
            "prompt_ids": torch.tensor(list(sched_req.origin_input_ids), dtype=torch.int32),
            "output_ids": torch.tensor(list(sched_req.output_ids), dtype=torch.int32),
            "prompt_tail_positions": p_pos[-n_tail:].contiguous(),
            "prompt_tail_input_ids": cat(req.p_ids, (0,), torch.int32)[-n_tail:].contiguous(),
            "prompt_tail_hidden": cat(req.p_hid, (0, len(TAP_LAYERS), H), torch.bfloat16)[-n_tail:].contiguous(),
            "prompt_tail_experts": cat(req.p_exp, (0, NUM_LAYERS, TOPK), torch.int16)[-n_tail:].contiguous(),
            "gen_positions": cat(req.g_pos, (0,), torch.int32),
            "gen_input_ids": cat(req.g_ids, (0,), torch.int32),
            "gen_hidden": cat(req.g_hid, (0, len(TAP_LAYERS), H), torch.bfloat16),
            "gen_experts": cat(req.g_exp, (0, NUM_LAYERS, TOPK), torch.int16),
        }
        save_file(tensors, os.path.join(out_dir, "record.safetensors"))
        manifest = {
            "rid": rid,
            "run": run,
            "conv": conv,
            "turn": turn,
            "written_unix": time.time(),
            "wall_s": round(time.time() - req.t0, 1),
            "prompt_len": int(tensors["prompt_ids"].shape[0]),
            "output_len": int(tensors["output_ids"].shape[0]),
            "prefill_chunks_tokens_s": req.prefill_chunks,
            "decode_s_per_step": req.decode_s,
            "tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype).replace("torch.", "")} for k, v in tensors.items()},
            "tap_layers": TAP_LAYERS,
            "tail_tokens": TAIL,
            "notes": (
                "hidden = residual stream after decoder layer tap_layers[k] (operator dtype bf16), "
                "i.e. MuseSpark1xModel aux_hidden_states for DFLASH, unpacked [tokens, 5, 8192] "
                "(DFLASH packs them as cat(dim=-1) -> [tokens, 40960] in tap_layers order). "
                "experts = routed top-8 global expert ids per MoE layer (all 62 layers), router order. "
                "gen_* rows: decode step i (i>=1) consumes output_ids[i-1]; the last output token is never "
                "a forward input, so gen rows = output_len - 1. Positions are absolute token positions."
            ),
            **self.meta,
        }
        with open(os.path.join(out_dir, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=1)
        _log(f"wrote {out_dir}: prompt {manifest['prompt_len']} out {manifest['output_len']} "
             f"tail {n_tail} gen rows {tensors['gen_hidden'].shape[0]}")


def build_meta():
    commit = os.environ.get("SGLANG_BUILD_COMMIT")
    try:
        commit = subprocess.check_output(
            ["git", "-C", "/sgl-workspace/sglang", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # noqa: BLE001
        pass
    return {
        "sglang_commit": commit,
        "model": os.environ.get("RIG_PAGER_MODEL"),
        "flags": os.environ.get("RIG_SERVER_FLAGS", ""),
        "paging": "K=32 slots, waves = EP8 rank ranges, fp32 sum of wave outputs, TP1, eager",
    }
