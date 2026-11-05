# Final entries

## submission.py: the entry on the board

- **File:** `final/submission.py`, the local `sub_v337.py`, byte-identical to what was submitted. The file was last
  written 9 minutes before the run.
- **Job:** e406a6501b0447fc, scored run, 2026-11-04 16:51 UTC, judge node ...bvj3jaur.
- **Score:** speedup 2.5163 (CI 2.4786-2.5541), 5/5 tests passed.
- **Final standing:** rank 56 of 1,422 ranked teams on the muse_moe_w4a16 board, unchanged by the organisers' review
  (finished Nov 11). The board counts 142 scored attempts for us. That matches results/submissions.csv: 144 scored-run
  rows, of which 2 failed with a judge infrastructure error.
- **Per shape (judge H200, us):**

  | shape | SGLang | ours | speedup | speed of light |
  |---|---|---|---|---|
  | decode 1 (bs 1) | 80.37 | 23.83 | 3.373x | 11.42 |
  | decode 16 (bs 16) | 189.07 | 87.44 | 2.162x | 52.52 |
  | decode 32 (bs 32) | 206.99 | 119.68 | 1.729x | 70.76 |
  | verify 1 (bs 8) | 150.51 | 63.37 | 2.375x | 37.32 |
  | verify 16 (bs 128) | 473.06 | 172.06 | 2.749x | 101.34 |
  | verify 32 (bs 256) | 620.53 | 201.33 | 3.082x | 108.94 |

- **Inside:** one kernel launch per call, chosen by batch size M:
  - **M = 1:** D1K, our dedicated bs-1 kernel (kernels/d1k_bs1.cu).
  - **M <= 16:** our persistent MoE kernel (kernels/moe_persistent.cu). Its A path covers experts with <= 8 tokens: 36
    KB TMA weight units, an NVFP4 -> BF16 register decode, mma.sync m16n8k16, and dynamic unit queues. Its wgmma W path
    covers hotter experts. One kernel does routing, both GEMMs, SwiGLU, the post-expert RMSNorm and the weighted
    combine.
  - **17 <= M <= 384:** alygg77's public WGS kernel (Apache-2.0; README.md section 8) with our patches: EPIPK /
    EPIRCP / EPITANH epilogues, FINPP, FINLD, NOFENCE, MERGEF, runtime cost tables and FWARM.
  - **M > 384:** our persistent kernel again.

## submission_final_v341.py: the final code at the deadline

- **File:** `final/submission_final_v341.py` (`sub_v341.py`).
- **How it differs from the board entry (v337):**
  - **v338:** D1_PFW, an L2 pre-fill of D1K's partial-write lines (~+0.5% at d1 on the H200).
  - **v340:** D8K, a D1K variant for M = 2..4, used only on nearby shapes (none of the scored shapes has M in 2..4).
  - **v341:** D1_PEK=4 (D1K's partial-buffer-empty wait once per 4 items). In an H200 lab it gave +0.7..+1.6% at d1
    against same-placement controls, with bitwise-identical outputs.
  - Everything else, including the A path, the W path and all knobs, is the same as v337.
- **Scored runs of this code:**
  - The file itself: job 85229f95417a4519, 2.4756.
  - Config variants of the same code (job IDs in results/submissions.csv): 2.4631-2.4988.
  - Best: sub_v341p8.py, job 7a985605407b479a, 2.4988 (d1 3.498x).
- **Why the board entry scores higher:**
  - Judge-node effect: node ...bvj3jaur measured ~1.5-2% faster on this problem. Every score above 2.49, including
    v337's 2.5163 and v296's 2.5123, came from it, and none of the 20 runs of the v340/v341 family landed there.
  - v341's changes only touch d1 (faster in paired H200 labs) and M = 2..4. The other five scored shapes run
    identical code.
- We consider v341 the best code, and the board entry the best draw.

## Clean status

Neither file has anything special-cased for the judge.
- No timing or harness interaction. No output caching or replay.
- Weights are repacked in prepare() but stay NVFP4. Activations stay BF16. Accumulation is FP32.
- The external W path's SwiGLU uses tanh.approx.f32 for the sigmoid (EPITANH) on M 33-384: about 4-5.6e-4 relative
  change at the output, below BF16 rounding, and all judge checks passed. We had first rejected it on accuracy grounds
  before shipping it for about 1.1% (see the README's integrity notes). The organisers' Nov 10 rules review classed it
  as allowed, with this disclosure.
- `final/submission.py` line 11379 is an unused 142 KB single-line CUDA string (`helper0`), never built.
- No run was withdrawn or flagged.
