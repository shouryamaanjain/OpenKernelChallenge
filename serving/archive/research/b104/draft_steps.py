#!/usr/bin/env python3
"""Drafter proposals of two rig runs (RIG_DUMP_DRAFTS) by verify-step size: how many steps of each size (numel =
requests x block) each run has and how many are equal, in order.
    draft_steps.py DIR_A DIR_B"""
import collections
import sys

import torch

a = torch.load(f"{sys.argv[1]}/drafts.pt")
b = torch.load(f"{sys.argv[2]}/drafts.pt")
n = min(len(a), len(b))
by = collections.Counter(x.numel() for x in a)
eq = collections.Counter(a[i].numel() for i in range(n) if a[i].shape == b[i].shape and torch.equal(a[i], b[i]))
print(f"verify steps a/b {len(a)}/{len(b)}; by numel (requests x block): "
      + "; ".join(f"{k}: {by[k]} steps, {eq[k]} equal" for k in sorted(by)))
print("DRAFT STEPS", "ALL EQUAL" if len(a) == len(b) and sum(eq.values()) == n else "DIFFER")
