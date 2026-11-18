"""Check a static expert placement at the weight level (RIG_DUMP_EXPERT_SUMS dumps of two launches).

    python expert_sums_diff.py DIR_TRIVIAL DIR_PLACED PLACEMENT_JSON
For every expert-stacked tensor of every layer: the placed launch's value at physical expert p must equal
the trivial launch's value at logical expert placement[layer][p] (rank = id // local, slot = id % local).
Router tensors must be unchanged.
"""
import glob
import json
import re
import sys

import torch

a_dir, b_dir, placement = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))["physical_to_logical_map"]
ra = [torch.load(f) for f in sorted(glob.glob(a_dir + "/rank*.pt"))]
rb = [torch.load(f) for f in sorted(glob.glob(b_dir + "/rank*.pt"))]
ranks = len(ra)
bad = total = 0
for name in sorted(ra[0]):
    if name.endswith("._expert_map"):  # physical id -> local slot: not a weight
        continue
    layer = int(re.search(r"\.layers\.(\d+)\.", name).group(1))
    p2l = placement[layer]
    n = len(p2l)
    first = ra[0][name]
    if first.shape[0] == n:  # replicated on every rank (router)
        full_a, full_b = first, rb[0][name]
        same_everywhere = all(torch.equal(r[name], rb[0][name]) for r in rb)
    else:  # local expert slots: concatenate ranks into physical order
        full_a = torch.cat([r[name] for r in ra])
        full_b = torch.cat([r[name] for r in rb])
        same_everywhere = True
    # the router keeps logical order (it selects logical experts and emits their physical ids)
    want = full_a if ".mlp.gate." in name else full_a[torch.tensor(p2l)]
    ok = torch.equal(full_b, want) and same_everywhere
    total += 1
    if not ok:
        bad += 1
        if bad <= 12:
            wrong = (full_b != want).nonzero().flatten().tolist()
            unpermuted = torch.equal(full_b, full_a)
            print(f"MISMATCH {name}: shape {tuple(first.shape)} {len(wrong)}/{n} slots differ; equals the trivial order: {unpermuted}")
print(f"{total} tensors over {ranks} ranks, {bad} not in placement order")
sys.exit(1 if bad else 0)
