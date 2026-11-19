#!/usr/bin/env python3
"""b117: drafter-walk and lookup-chain acceptance BEFORE vs AFTER the reply's natural end (first <|eot|>) on the
fresh1 recordings (CPU only). Uses b115's per-anchor dump and definitions (research/b115/fresh_report.py: walk =
the real drafter's greedy walk teacher-forced on the recorded reply; chain = research/b118/out_lookup.py lookup,
lead capped at 7).
    python3 research/b117/eot_split.py [/opt/dlami/nvme/okc/b115/freshF1/dense__none__r0]
Anchor p (0..218) drafts output positions p+1..p+7. With e = index of the first <|eot|> in the reply:
  before = anchors p < e (their drafts start at or before the eot), after = anchors p >= e.
Sequential (b115's walk: start at p=0, advance 1 + accepted): natural tok/step = (e+1) / steps whose anchor < e
(the steps a reply ending at its eot needs, prefill token counted); forced tok/step = (219-e) / the other steps.
"""
import os
import sys

import numpy as np

sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b115")
from fresh_report import load_turns, read_ids, seq_steps  # noqa: E402

EOT, EOM, EOTEXT = 200008, 200007, 200001
dump = sys.argv[1] if len(sys.argv) > 1 else "/opt/dlami/nvme/okc/b115/freshF1/dense__none__r0"
records = "/opt/dlami/nvme/okc/records/fresh1"
T = load_turns(dump, records)


def first(out, tok):
    w = np.nonzero(out == tok)[0]
    return int(w[0]) if len(w) else None


print("| turn | first eot | first eom | natural share | forced share | walk acc before | walk acc after | "
      "chain acc before | chain acc after | walk tok/step natural | walk tok/step forced | anchors before/after |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
pool = {k: [] for k in ("wb", "wa", "cb", "ca")}
nat_tok = nat_steps = for_tok = for_steps = 0
whole_tok = whole_steps = 0
for t in T:
    conv, turn = t["name"].split("/")
    out = read_ids(os.path.join(records, conv, turn, "record.safetensors"))["output_ids"]
    n = len(out)
    e = first(out, EOT)
    eom = first(out, EOM)
    e_eff = e if e is not None else n  # no eot: the whole reply is natural
    p = np.arange(len(t["walk"]))
    b, a = p < e_eff, p >= e_eff
    wb, wa = t["walk"][b], t["walk"][a]
    cb, ca = t["chain"][b], t["chain"][a]
    for k, v in (("wb", wb), ("wa", wa), ("cb", cb), ("ca", ca)):
        pool[k].append(v)
    steps, visited = seq_steps(t["walk"], n)
    visited = np.array(visited)
    s_nat = int((visited < e_eff).sum())
    s_for = steps - s_nat
    nat_tok += min(e_eff + 1, n)
    nat_steps += s_nat
    for_tok += max(0, n - 1 - e_eff)
    for_steps += s_for
    whole_tok += n
    whole_steps += steps

    def m(x):
        return f"{x.mean():.2f}" if len(x) else "-"

    tps_n = f"{min(e_eff + 1, n) / s_nat:.2f}" if s_nat else "-"
    tps_f = f"{(n - 1 - e_eff) / s_for:.2f}" if s_for and e is not None else "-"
    print(f"| {t['name']} | {e if e is not None else 'none'} | {eom if eom is not None else 'none'} | "
          f"{100 * min(e_eff + 1, n) / n:.0f}% | {100 * max(0, n - 1 - e_eff) / n:.0f}% | {m(wb)} | {m(wa)} | {m(cb)} | "
          f"{m(ca)} | {tps_n} | {tps_f} | {int(b.sum())}/{int(a.sum())} |")
c = {k: np.concatenate(v) for k, v in pool.items()}
print(f"\nPooled over {len(T)} turns ({len(c['wb'])} anchors before the first eot, {len(c['wa'])} after):")
print(f"  walk accepted drafts per anchor: before {c['wb'].mean():.2f}, after {c['wa'].mean():.2f}")
print(f"  chain accepted drafts per anchor (lead capped at 7): before {c['cb'].mean():.2f}, after {c['ca'].mean():.2f}")
print(f"  sequential walk tokens/step: natural part {nat_tok}/{nat_steps} = {nat_tok / nat_steps:.2f}; forced part "
      f"{for_tok}/{for_steps} = {for_tok / max(1, for_steps):.2f}; whole 220-token replies {whole_tok}/{whole_steps} = "
      f"{whole_tok / whole_steps:.2f}")
print(f"  share of the 220 x {len(T)} tokens before / after the first eot: {100 * nat_tok / whole_tok:.0f}% / "
      f"{100 * for_tok / whole_tok:.0f}%")
