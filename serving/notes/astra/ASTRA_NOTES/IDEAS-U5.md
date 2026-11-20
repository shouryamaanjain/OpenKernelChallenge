# U5 — my forecast before the rebuild

Today I would spend the existing seven rows on a long copy when the suffix matches 16 tokens. On the prompt screen that buys roughly 0.225 × (5.87 − 4.67) = 0.27 tokens per verify, taking a 4.01-token step to 4.28. The measured sequential gain is 4.9%. Sequential replay matters because a longer acceptance moves the next anchor. Even perfect hindsight over walk versus chain at minimum length 3 gives only 1 + 3.007 × 1.169 = 4.52 tokens on those fixed blocks. By 15:00 I would ship the simple policy to replay, compare thresholds on held-out complete replies and report per-turn regressions. The missing measurement is walk acceptance at precisely the output anchors where we would substitute.

With a week I would build variable-length target verification. Reuse the seven-row walk on weak matches and spend extra verification rows on long copies with conflicting continuations ruled out by past occurrences. At the fresh replies’ sampled positions, an optimistic 32-draft illustration gives 0.46 × (1 + 13.9) + 0.54 × 4 = 9.0 tokens per verify. This assumes the same coverage after jumping over copied runs. The old judge’s actual fixed-width extension bought 0.6 tokens, from 3.9 to 4.5. I would first reproduce that result, then train a width chooser on the *marginal* probability of reaching each extra row, with a batch token budget.

At one user, eight extra rows raise 10.5 ms to 12.1 ms. A 3.9-to-4.5 gain then breaks even. At four, 12 ms becomes about 13.2 ms, giving roughly 5% throughput gain. At 32 users we only have a 20-active proxy. At that occupancy, widening one request costs about 0.28 ms on 28 ms. Widening all 20 at that marginal rate would cost 5.6 ms and lose throughput at 4.5 tokens. Measure actual occupancy and marginal cost at 32. Fixed-width substitution pays only search/apply overhead at all three loads.

A stale prefix after slot recycling, rollback or a later-turn radix hit can yield a convincing copy from the wrong request. Seed the complete cached prefix on final prefill, retain mixed decode tails, and advance using device-confirmed tokens. Page residency cannot establish token identity. Padded lanes must neither vote against a real greedy batch nor write proposals. One sampled real row vetoes substitution everywhere because its sparse proposal probabilities cover only lattice tokens. TP ranks need the same anchor, row order, commits and deterministic latest tie. Teacher-forced replay exercises none of these lifecycle boundaries.

## U6 — shipment decision

I would ship the confidence gate at match ≥16 and confidence <0.5. On fresh replies it saved 2.5% of sequential steps with no observed losing turn; nine turns still leave room for a loss on new traffic.
Plain copying gained only 0.03 drafts at matched fresh anchors. The judge’s 4.0 tokens per step says little about the walk *at matched anchors*, where the two policies differ.
The hard-screen fitted chooser is a different rule. Its +6.0% supports choosing conditionally, but the proposed confidence threshold still needs its own hard-screen result.
I would check stock, plain ≥16 and gated ≥16 at the same load and request mix. My single regime diagnostic is the percentage change in accepted tokens per verify for plain ≥16 versus stock.
A lift near 5–10% supports the copy advantage seen on prompt text; a lift near zero supports fresh-reply-like competition. The third check measures the policy we would actually ship. I would retain the 131,072-token window.

## U7 — union rule

Go. I would ship the union for the judge’s agentic traffic and score it on pooled tokens per step.
On 25 agentic records the union gained 3.14% over the armed gate; the paired 95% interval was +1.95% to +4.49%.
Agreement lets a short history match earn more evidence before the first token the two proposals actually contest.
My main concern is repeated boilerplate where both proposals agree on the syntax and the historical value at the fork belongs to a different call.
That failure could dominate if a few long judge requests contain many such forks. The nine fresh turns leave that possibility open.
