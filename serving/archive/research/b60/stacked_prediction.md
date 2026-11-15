# Batch 60 job 3: the stacked candidate (patch-U's flags + lending v2 + route rows v2)

All E, unless marked.

## Inputs

**patch-U's range** (Batch 51 decision kit, `mem-fraction-static` 0.78):
- 32 users: 30,700-32,200 tok/s/GPU;
- TTFT first 69-74 s.

**Lending v2 on U, i.e. W** (Batch 57): U × 1.008..1.018.

**Route rows v2 against the v2 plan's loans, slowest rank's expert stage** (b59 `layouts.log`, model S):

| Rows | H100 | H200-like |
|---|---|---|
| 16K | -10.7% | -9.2% |
| 12K | -7.7% | -6.5% |
| 8K | -9.6% | -7.9% |
| ≤ 6.6K | 0 (already one launch) | 0 |

**Your launch-step bench** (M): +51 us at 16,370 and +70 us at 8,185, then about 280 ns/row against 220 over the first
few hundred rows.
- Model S predicted +80 us at both boundaries, and about +210 us of excess at +600 rows.
- So model S overstates the tail-launch cost: × 0.64 at the 16K boundary, × 0.88 at 8K, and about × 0.4 deeper into
  the tail.
- Most of route rows v2's gain at 16K is that tail plus the per-launch fixed cost, because the full launches' pass
  counts barely change. **Bench-scaled figures: -10.7% × 0.64 ≈ -6.8% (H100), -9.2% × 0.64 ≈ -5.9% (H200-like).**
- At 8K: × 0.88 ≈ -8.4% / -7.0%. At 12K, × 0.75: -5.8% / -4.9%.

**Expert share of a 16K-chunk layer:** about 42% (Batch 51's budget, 3.7-4.1 of 8.5-8.9 ms, with v2's x0.796 / 0.828
applied). The later-turn SP batches have a 57% expert share (Batch 57).

**32-user wall under U** (Batch 55 / 57 model): 132.6 s at 31,450, split as:
- first wave about 81 s;
- later-turn SP about 15 s (about 40 batches of 6.1-6.6K rows);
- replicated later-turn batches of 2.0-2.4K rows (one launch already);
- decode about 30 s (untouched: route rows only above 1,024 tokens).

## 32 users

**First wave:** 81 s × 42% × 9.2% = **-3.1 s** (model S, H200-like). Bench-scaled: -2.0 s.

**Later-turn SP batches:**
- If they stay at 6.1-6.6K rows: 0. After lending a rank holds ≤ 7K < 8,185 rows, so they were one launch already.
- If U's pool makes them 8-12K: 15 s × 57% × 6.5-7.9% = -0.6..-0.7 s (bench-scaled -0.4..-0.6 s).
- Range: 0..-0.7 s.

**New costs of the layout (I):**
- `route_starts_kernel` now runs a per-expert prefix in a single 1,024-thread block (serial cross-warp sums, and the
  per-launch totals computed by ≤ 8 threads of 1,024 serial reads each). Estimated 20-60 us per call, about 60 calls per
  chunk: +1.2..3.6 ms per 0.53 s chunk, i.e. **-0.2..-0.7%**, until fixed (fix in `review.md` F3).
- The larger cross-build restore (up to about +50 us on the short call after a large one): negligible.

| | tok/s vs W | Stacked vs U | On U's 30,700-32,200 |
|---|---|---|---|
| model S, H200-like | +1.9..+2.8% | × 1.027..1.047 | 31,500-33,700 |
| bench-scaled | +1.1..+1.8% | × 1.019..1.036 | 31,300-33,400 |

**Central: about 32,400 tok/s/GPU** (U's centre 31,450 × 1.012 × 1.018), i.e. +3.0% over U.

TTFT first: the first wave drops 2.0-3.1 s from U's 69-74 s, i.e. about 66-72 s.

## 1, 4 and 16 users

**First-turn 16K chunks** are 22-24% of the 1-user wall, and 41% / 56% of GPU time at 4 / 16 users (Nov 15 budget).
After U and W these shares are a little lower.
- Later turns at 1 / 4 users are TP prefills of 750-3,000 tokens (already one launch).
- At 16 users some later SP batches may reach 8K.
- Decode is unaffected.

| Load | Layout (model S H200-like) | Bench-scaled | With W's own gain (Batch 57 ratio) |
|---|---|---|---|
| 1 user | +0.9% | +0.6% | +1.0..+1.3% over U |
| 4 users | +1.6% | +1.0% | +1.7..+2.3% over U |
| 16 users | +2.2% (+0..0.3 later turns) | +1.4% | +2.4..+3.5% over U |

Layout columns are before `route_starts_kernel`'s cost (-0.05..-0.4% until fixed).

**TTFT first:** 1 user about -0.14 s (on about 3.6 s); 4 users about -0.33 s (on about 8.4 s).

## Memory

**+629 MB of scratch** (1,056 against 427 MB per device), allocated before KV sizing. At the judge's 5.47 KB per KV
token (19.68 GB = 3.60M tokens in run 724b81b5) that is **-115K tokens** at any mem-fraction.
- At 0.73: -3.2% of the pool.
- At 0.78 the pool is about 7 GB larger, about 4.9M tokens (E), so about -2.4%.
- Still well above the 2.75M working set at 32 users.

## What would make it wrong
- **Tail cost:** the judge's per-launch tail cost relative to the H100. The H200's faster HBM shrinks the tail
  re-stream, so the H200-like column is the better guide; the bench-scaled column is the floor.
- **`route_starts_kernel`:** if it costs more than about 60 us per call, it eats a third of the gain. Time it in the
  queued bench.
- **Batch sizes:** later-turn SP batches that stay at about 6K get nothing from this change.
