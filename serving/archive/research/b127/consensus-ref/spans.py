#!/usr/bin/env python3
"""b127 consensus-ref: assistant spans of the recorded prompt dumps and the clipped fresh replies. CPU only.

Span definition that REPRODUCES Astra R16/R17 (76 spans, 5,903 tokens, walk 1,347 verify steps; checked Nov 19):
  - assistant message = `<start>` 200022 followed by "assistant" 140680, then header tokens (" to=commentary", ...)
    up to `<msg>` 200023, then content up to the next `<eom>` 200007 / `<eot>` 200008.
  - the span's tokens run from the `<start>` token THROUGH the end token (inclusive), capped at 220 tokens;
  - the first verify step's anchor is the token just before `<start>`; anchors visited at relative q = 0.. while
    q < L (q = index of the anchor counted from the token before `<start>`); every step adds 1 + accepted;
    blocks that run past the span end simply stop the walk (only the L span tokens are counted);
  - kept only when the anchors from the token before `<start>` to the span's last token are all dumped and valid
    (all 7 true tokens known); the 25 agentic (place1) dumps give 76 such spans in 20 records.
  NOTE: the general (gen1) dumps hold 122 more assistant ("to=user") spans (prompt_spans(group="general"));
  Astra's 76 are the agentic ones only (group="agentic", the default).
  mode="content" gives the variant that starts right after `<msg>` (first anchor = `<msg>`), end token included
  (76 spans, 5,410 tokens).

Clipped fresh replies (reproduces 467 tokens, walk 105 steps): output_ids up to and INCLUDING the first `<eom>` /
`<eot>` (capped at 220), scored like research/b115/chooser_grid.seq_fresh: first output token free (prefill),
anchors p = 0.. while p < L - 1, tokens = L.

API (all indices into a record's sorted anchor arrays, as in analyze.load / div_rule.build):
  find_spans(ids, pos, valid, cap=220, mode="astra") -> list of dict(k0, L, kind, start)
  prompt_spans(group="agentic", mode="astra") -> list of dict(name, rec, group, k0, L, kind, start)  (name = dump name)
  fresh_clip_lengths() -> dict name "conv/turn" -> L
  seq_span(acc, k0, L) -> (steps, tokens=L, visited anchor indices)       (prompt spans)
  seq_clip(acc, L) -> (steps, tokens=L, visited)                           (clipped replies, = seq_fresh(acc, L))
"""
import glob
import json
import os
import struct

import numpy as np

PROMPT = "/opt/dlami/nvme/okc/b115/main/dense__none__r0"
FRESH = "/opt/dlami/nvme/okc/b115/freshF1/dense__none__r0"
RECORDS = "/opt/dlami/nvme/okc/records"
FRESH_RECORDS = "/opt/dlami/nvme/okc/records/fresh1"
START, ASSISTANT, MSG, EOM, EOT = 200022, 140680, 200023, 200007, 200008
CAP = 220


def _read(path, keys):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        out = {}
        for k in keys:
            s, t = hdr[k]["data_offsets"]
            f.seek(8 + n + s)
            out[k] = np.frombuffer(f.read(t - s), dtype=np.int32).astype(np.int64)
    return out


def prompt_ids(rec):
    """rec = 'place1/t00010' -> prompt ids of turn 000."""
    return _read(os.path.join(RECORDS, rec, "000", "record.safetensors"), ("prompt_ids",))["prompt_ids"]


def find_spans(ids, pos, valid, cap=CAP, mode="astra"):
    """Assistant spans fully covered by the dumped anchors pos (sorted, contiguous) with validity valid."""
    lo, hi = int(pos[0]), int(pos[-1])
    assert (np.diff(pos) == 1).all()
    out = []
    for i in np.nonzero(ids == START)[0]:
        i = int(i)
        if i + 1 >= len(ids) or ids[i + 1] != ASSISTANT:
            continue
        j = i + 2
        while j < len(ids) and ids[j] != MSG and ids[j] != START:
            j += 1
        if j >= len(ids) or ids[j] != MSG:
            continue
        e = j + 1
        while e < len(ids) and ids[e] not in (EOM, EOT):
            e += 1
        if e >= len(ids):
            continue
        s = i if mode == "astra" else j + 1
        L = min(e - s + 1, cap)
        a0 = s - 1  # first anchor
        if a0 < lo or s + L - 1 > hi or not valid[a0 - lo: s + L - lo].all():
            continue
        out.append(dict(k0=a0 - lo, L=int(L), start=s, end=e, kind=_kind(ids[i + 2: j]), full=(e - s + 1) <= cap))
    return out


_HDR = {}


def _kind(hdr_ids):
    key = tuple(int(x) for x in hdr_ids)
    if key not in _HDR:
        _HDR[key] = "hdr" + "-".join(str(x) for x in key)
    return _HDR[key]


def prompt_spans(group="agentic", mode="astra", cap=CAP):
    out = []
    for f in sorted(glob.glob(os.path.join(PROMPT, "*.npz"))):
        name = os.path.basename(f)[:-4]
        g = "agentic" if name.startswith("place1") else "general"
        if group is not None and g != group:
            continue
        z = np.load(f)
        o = np.argsort(z["pos"])
        pos = z["pos"][o]
        valid = (z["true7"][o] >= 0).all(1)
        rec = name.split("_000@")[0].replace("__", "/")
        for sp in find_spans(prompt_ids(rec), pos, valid, cap, mode):
            sp.update(name=name, rec=rec, group=g)
            out.append(sp)
    return out


def fresh_clip_lengths(cap=CAP):
    out = {}
    for f in sorted(glob.glob(os.path.join(FRESH, "*.npz"))):
        name = os.path.basename(f)[:-4]
        conv_part, turn = name.rsplit("_", 1)
        conv = conv_part.split("__", 1)[1]
        o = _read(os.path.join(FRESH_RECORDS, conv, turn, "record.safetensors"), ("output_ids",))["output_ids"]
        e = next((k for k, t in enumerate(o) if t in (EOM, EOT)), len(o) - 1)
        out[f"{conv}/{turn}"] = int(min(e + 1, cap, len(o)))
    return out


def seq_span(acc, k0, L):
    q, steps, vis = 0, 0, []
    while q < L:
        vis.append(k0 + q)
        steps += 1
        q += 1 + int(acc[k0 + q])
    return steps, L, vis


def seq_clip(acc, L):
    p, steps, vis = 0, 0, []
    while p < L - 1:
        vis.append(p)
        steps += 1
        p += 1 + int(acc[p])
    return steps, L, vis


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b115")
    from analyze import load
    from chooser_grid import lead
    sp = prompt_spans()
    W = {r["name"]: lead(r["drafts"], r["true7"]) for r in load(PROMPT)}
    st = sum(seq_span(W[s["name"]], s["k0"], s["L"])[0] for s in sp)
    print(f"assistant spans: {len(sp)} in {len(set(s['rec'] for s in sp))} records, {sum(s['L'] for s in sp)} tokens, "
          f"walk {st} steps (Astra: 76, 20, 5903, 1347)")
    cl = fresh_clip_lengths()
    print(f"clipped replies: {len(cl)}, {sum(cl.values())} tokens (Astra: 9, 467)")
