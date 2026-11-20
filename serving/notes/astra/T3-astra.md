## 1. Layout selection

**Keep the +0.5% threshold. I would add no TTFT or decode-p50 tie-breaker.** The archive contains 29 JSONs, of which 27 have usable rungs. There are six exact patch-and-flags check/scored comparisons. Check throughput was 1.85% below scored at four users, 1.96% below at 16, and 0.32–0.73% below across four pairs at 32. There is no one-user pair. Median three-repetition spreads were 8.54%, 3.94% and 1.16% at 1/4/16 users. At 32, `spread=0` means one repetition. Across the four 32-user pairs, absolute first-TTFT differences reached 1.17% and decode-p50 differences reached 3.79%. Neither improves on throughput there. [Nov 18 scored rungs](/home/ubuntu/okc-work/serving/rig/logs/judge-04114142.json:337) · [Four-user check](/home/ubuntu/okc-work/serving/rig/logs/judge-61fae6f0.json:261)

| Assumed uncertainty in Delta | True +2%: choose two | True 0%: choose D | True −2%: choose D |
|---|---:|---:|---:|
| Node variation alone, SD 0.70 percentage points | 1.7% | 24% | <0.1% |
| Including uncertainty in q9’s gain, SD 1.45 points | 15% | 37% | 4.3% |

These are **sensitivity estimates**, with ±2% defined in weighted-score units. I applied Rule 1’s weights to stock readings from five distinct scored nodes, retaining within-node rung covariance. I treated the separate 4/32-user check draws and the two days as independent, then used centered normal errors. The second row adds an illustrative common one-point SD in the assumed q9 gain. Its contribution is `1.27 × 1 point`. At zero, either layout has equal throughput value. The table reports selection of the more memory-intensive one. Actual error rates remain unidentified because q9 and layout change together.

## 2. Memory caps

**Keep the −1.5 GB cap and tighten row sizing.**

Full-run memory minus the worst exact matched check was **+1.4, +0.1, +12.1 and −0.2 GB** across four days. Only the last day covered multiple check loads. Keep `1.60 GB/row` and the `0.5 GB` sizing margin. Anchor the prediction at `max(full, worst matched check)`. A −1.5 GB check leaves 3.5 GB to the legal peak. One successful prediction provides little basis for reducing that margin. [Flagged peak](/home/ubuntu/okc-work/serving/rig/logs/judge-e9e77289.json:76)

## 3. Invalid evidence and falsified assumptions

**Keep surprising throughput readings in Rule 1.** An incomplete ladder, excluded rung, wrong SHA/flags, or failed correctness/TTFT gate makes that run ineligible as layout evidence. If tonight’s full-minus-worst-check gap exceeds 3.5 GB, a candidate must leave that observed gap plus 0.5 GB below the legal peak. A small-load reading above −4.5 GB falsifies the optimistic memory forecast alone. Neither 33,600 nor 32,950 at 32 users overrides Delta. [Registered predictions](/home/ubuntu/okc-work/serving/rig/RESEARCH_LOG.md:6121) · [Memory forecast](/home/ubuntu/okc-work/serving/rig/RESEARCH_LOG.md:6650)

## Second verify branch

I would close the sibling experiment for this run. A free sibling confined to the one-user rung buys at most `0.10 × 0.60 × 13.27% = 0.80%` on replay traffic. Sharing prefix rows could improve marginal cost, but even zero cost across all decode gives approximately **6.5%** on that traffic. [Replay counts](/home/ubuntu/okc-work/serving/rig/RESEARCH_LOG.md:7033)
