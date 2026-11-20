---
name: okc-serving-compute-constraint
description: "Serving track compute budget - no 8-GPU rental; only the 1x H100 spot box plus the judge's daily runs"
metadata:
  node_type: memory
  type: project
  originSessionId: b4eabac4-3a0e-4bb8-aefa-10559eea4986
  modified: 2026-11-11T19:31:13.676Z
---

The user said on 2026-11-11 that they cannot rent an 8x H100/H200 node. For the whole serving track (2026-11-12 to 2026-11-19) the only compute is this 1x H100 **spot** instance and the judge (1 scored + 3 check runs per day).

**Why:** budget/availability; stated by the user in reply to my recommendation to rent a node.

**How to apply:** do not propose renting hardware again. Real-weight behaviour (draft acceptance, KV-cache pressure, 8-GPU all-reduce cost, end-to-end timing) can only be observed through judge check runs, so design each check run as a measurement, and validate everything else locally (dummy-weight server, component microbenchmarks at per-rank shapes, numerical-equivalence tests). The box is a spot instance and can be reclaimed: keep rig scripts and notes on disk under `/home/ubuntu/okc-work/serving/` and ask before relying on anything that lives only in RAM or `/tmp` (my interpretation: off-box backup needs the user's go-ahead, since pushing to a remote is outward-facing). See [[okc-serving-local-env]], [[okc-serving-track-facts]].
